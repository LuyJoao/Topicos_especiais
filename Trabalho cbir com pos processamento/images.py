import cv2
import numpy as np
import os, json, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.cluster import KMeans

PATH_DATASET = 'dataset/'
PATH_QUERIES  = 'queries/'
PATH_RESULTS  = 'results/'
os.makedirs(PATH_RESULTS, exist_ok=True)

RESIZE_WIDTH  = 800
ALPHA = 0.60
BETA  = 0.40

GT = {
    '01.png':'A','02.png':'A',
    '03.png':'B','04.png':'B',
    '05.png':'C','06.png':'C',
    '07.png':'D','08.png':'D','09.png':'D','10.png':'D','11.png':'D',
    '12.png':'E','13.png':'E','14.png':'E','15.png':'E',
    **{f'{i:02d}.png':'FILLER' for i in range(16,26)}
}

QUERY_CATS = {
    '01.png':'A',
    '02.png':'B',
    '03.png':'C',
    '04.png':'D',
    '05.png':'E'
}

sift  = cv2.SIFT_create(nfeatures=500)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))

flann = cv2.FlannBasedMatcher(
    {'algorithm': 1, 'trees': 5},
    {'checks': 50}
)

def resize_img(img):
    h, w = img.shape[:2]
    scale = RESIZE_WIDTH / w
    return cv2.resize(img, (RESIZE_WIDTH, int(h * scale))), scale

def calc_iou(a, b):
    ax2, ay2 = a[0]+a[2], a[1]+a[3]
    bx2, by2 = b[0]+b[2], b[1]+b[3]

    ix = max(0, min(ax2,bx2) - max(a[0],b[0]))
    iy = max(0, min(ay2,by2) - max(a[1],b[1]))

    inter = ix * iy

    return inter / (a[2]*a[3] + b[2]*b[3] - inter + 1e-6)

def extract_desc(roi_bgr):
    gray = clahe.apply(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY))
    _, des = sift.detectAndCompute(gray, None)

    hsv  = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv],[0,1],None,[16,16],[0,180,0,256])

    cv2.normalize(hist, hist)

    return des, hist.flatten().astype(np.float32)

def minmax(arr):
    arr = np.array(arr, float)
    mn, mx = arr.min(), arr.max()

    return arr if mx == mn else (arr-mn)/(mx-mn)

def propose_regions(img):
    h, w = img.shape[:2]
    regions = set()

    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img)
    ss.switchToSelectiveSearchFast()

    for x,y,rw,rh in ss.process():
        if rw >= 40 and rh >= 40:
            regions.add((x, y, rw, rh))

    top_h = max(80, int(h * 0.25))

    for win_w, win_h, stride in [
        (200,120,60),
        (300,180,80),
        (400,240,100)
    ]:
        if win_w > w or win_h > top_h:
            continue

        for y in range(0, top_h - win_h + 1, stride):
            for x in range(0, w - win_w + 1, stride):
                regions.add((x, y, win_w, win_h))

    regions.add((0, 0, w, top_h))

    result = [
        (x,y,rw,rh)
        for x,y,rw,rh in regions
        if rw>=40 and rh>=40
    ]

    return result[:80]

def build_index():
    names = sorted(
        f for f in os.listdir(PATH_DATASET)
        if f.endswith('.png')
    )[:25]

    index = []

    print(f"\n{'='*55}\n  Indexando {len(names)} imagens\n{'='*55}")

    t0 = time.time()

    for i, name in enumerate(names):
        img_orig = cv2.imread(os.path.join(PATH_DATASET, name))
        img, _   = resize_img(img_orig)

        regions  = propose_regions(img)

        n_ok = 0

        for box in regions:
            x, y, w, h = box

            roi = img[y:y+h, x:x+w]

            if roi.size == 0:
                continue

            des, hist = extract_desc(roi)

            if des is None or len(des) < 2:
                continue

            index.append({
                'img':name,
                'box':box,
                'des':des,
                'hist':hist,
                'full':img
            })

            n_ok += 1

        print(
            f"  [{i+1:02d}/{len(names)}] {name:<12s} "
            f"{img.shape[1]}x{img.shape[0]}  →  {n_ok} regiões indexadas"
        )

    print(f"\n  Total regiões indexadas : {len(index)}")
    print(f"  Tempo de indexação      : {time.time()-t0:.1f}s")

    return index

def match_sift_ratio(des_q, des_db):
    if des_q is None or des_db is None:
        return 0

    if len(des_q) < 2 or len(des_db) < 2:
        return 0

    try:
        matches = flann.knnMatch(des_q, des_db, k=2)

        good = [
            m for pair in matches
            if len(pair)==2
            for m,n in [pair]
            if m.distance < 0.75*n.distance
        ]

        return len(good)

    except:
        return 0

def search(q_des, q_hist, q_box, index):
    raw = []

    for item in index:
        n_match = match_sift_ratio(q_des, item['des'])

        s_hist  = max(
            0.0,
            float(cv2.compareHist(
                q_hist.reshape(-1,1),
                item['hist'].reshape(-1,1),
                cv2.HISTCMP_CORREL
            ))
        )

        s_iou   = calc_iou(q_box, item['box'])

        raw.append({
            **item,
            'n_match':n_match,
            's_hist':s_hist,
            's_iou':s_iou
        })

    sift_n = minmax([r['n_match'] for r in raw])
    hist_n = minmax([r['s_hist']  for r in raw])
    iou_n  = minmax([r['s_iou']   for r in raw])

    for i, r in enumerate(raw):
        sv = 0.6*sift_n[i] + 0.4*hist_n[i]

        r['score_vis']   = sv
        r['score_iou_n'] = iou_n[i]
        r['score_final'] = ALPHA*sv + BETA*iou_n[i]

    raw.sort(key=lambda x: x['score_final'], reverse=True)

    seen, ranked = {}, []

    for r in raw:
        if r['img'] not in seen:
            seen[r['img']] = r
            ranked.append(r)

    # ---------------------------------------------------------------------------------
    # PÓS-PROCESSAMENTO: Agrupamento por Cluster (Cluster-Based Re-ranking)
    # ---------------------------------------------------------------------------------
    if len(ranked) >= 4:
        # Extrai os vetores de características baseados no Histograma HSV
        vetores = [r['hist'] for r in ranked]
        
        # Treina o modelo KMeans
        n_clusters = min(4, len(ranked))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(vetores)
        
        # Descobre a qual cluster a imagem de busca (query) pertence
        cluster_query = kmeans.predict([q_hist])[0]
        
        bonus_cluster = 0.15  # Bônus empírico
        
        for i, r in enumerate(ranked):
            r['cluster'] = clusters[i]
            # Aplica o bônus de re-ranqueamento se for do mesmo agrupamento latente
            if clusters[i] == cluster_query:
                r['score_final'] += bonus_cluster
                
        # Reordena baseado na nova pontuação final
        ranked.sort(key=lambda x: x['score_final'], reverse=True)
    # ---------------------------------------------------------------------------------

    return ranked

def precision_at_k(ranked, cat, k):
    return sum(GT.get(r['img'])==cat for r in ranked[:k]) / k

def average_precision(ranked, cat):
    hits, precs = 0, []

    for i, r in enumerate(ranked, 1):
        if GT.get(r['img']) == cat:
            hits += 1
            precs.append(hits/i)

    return float(np.mean(precs)) if precs else 0.0

def save_result_fig(q_img, q_name, ranked, q_cat):
    k = min(5, len(ranked))

    fig, axes = plt.subplots(1, k+1, figsize=(4*(k+1), 5.5))
    fig.patch.set_facecolor('#0d0d1f')

    axes[0].imshow(cv2.cvtColor(q_img, cv2.COLOR_BGR2RGB))

    axes[0].set_title(
        f'QUERY  {q_name}\nCategoria: {q_cat}',
        color='#f0c040',
        fontweight='bold',
        fontsize=11
    )

    axes[0].axis('off')

    for rank, (ax, r) in enumerate(zip(axes[1:], ranked[:k]), 1):
        disp = cv2.cvtColor(r['full'].copy(), cv2.COLOR_BGR2RGB)

        ax.imshow(disp)

        x,y,w,h = r['box']

        hit = GT.get(r['img']) == q_cat

        ax.add_patch(
            patches.Rectangle(
                (x,y),
                w,
                h,
                lw=2.5,
                edgecolor='lime' if hit else 'tomato',
                facecolor='none'
            )
        )

        label = '✓ RELEVANTE' if hit else '✗ NÃO REL.'
        
        # Recupera as informações sobre o cluster para exibir na UI visual
        cluster_info = f"Clus={r.get('cluster', '-')}  " if 'cluster' in r else ""

        ax.set_title(
            f"#{rank}  {r['img']}  [{GT.get(r['img'],'?')}]\n"
            f"Vis={r['score_vis']:.3f}  IoU={r['score_iou_n']:.3f}\n"
            f"{cluster_info}Final={r['score_final']:.3f}   {label}",
            color='lime' if hit else 'tomato',
            fontsize=8.5,
            fontfamily='monospace'
        )

        ax.axis('off')

    plt.suptitle(
        f"CBIR – Query {q_name}  |  SIFT + HSV + Cluster Re-ranking  |  α={ALPHA}  β={BETA}",
        color='white',
        fontsize=12,
        fontweight='bold',
        y=1.02
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(PATH_RESULTS, f'result_{q_name}'),
        dpi=130,
        bbox_inches='tight',
        facecolor=fig.get_facecolor()
    )

    plt.close()

def save_metrics_fig(metrics, map_score, mp5):
    fig, ax = plt.subplots(figsize=(12, 4))

    fig.patch.set_facecolor('#0d0d1f')
    ax.set_facecolor('#0d0d1f')

    ax.axis('off')

    hdrs = ['Query','Categoria','Top-1','Correto?','P@1','P@5','AP']

    rows = []

    for fname, m in metrics.items():
        hit = GT.get(m['top1'],'?') == m['cat']

        rows.append([
            fname,
            m['cat'],
            m['top1'],
            '✓' if hit else '✗',
            f"{m['P@1']:.2f}",
            f"{m['P@5']:.2f}",
            f"{m['AP']:.2f}"
        ])

    rows.append([
        '—',
        '—',
        'mAP / Mean P@5',
        '—',
        '—',
        f"{mp5:.2f}",
        f"{map_score:.2f}"
    ])

    tbl = ax.table(
        cellText=rows,
        colLabels=hdrs,
        loc='center',
        cellLoc='center'
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.25, 2.3)

    for (r,c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#1a3a6a')
            cell.set_text_props(color='white', fontweight='bold')

        elif r == len(rows):
            cell.set_facecolor('#1a1a35')
            cell.set_text_props(color='#f5a623', fontweight='bold')

        else:
            cell.set_facecolor('#1a1a35')
            cell.set_text_props(color='#e0e0e0')

        cell.set_edgecolor('#2d2d5e')

    ax.set_title(
        'Métricas de Avaliação – CBIR Tobacco800',
        color='white',
        fontsize=13,
        fontweight='bold',
        pad=15
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(PATH_RESULTS,'metrics_table.png'),
        dpi=140,
        bbox_inches='tight',
        facecolor=fig.get_facecolor()
    )

    plt.close()

def main():
    index = build_index()

    print(f"\n{'='*55}\n  Executando Queries\n{'='*55}")

    metrics = {}

    for qi in range(1, 6):
        qname = f'0{qi}.png'
        q_cat = QUERY_CATS[qname]

        q_img = cv2.imread(os.path.join(PATH_QUERIES, qname))

        if q_img is None:
            print(f"  [ERRO] {qname} não encontrada")
            continue

        q_img_r, _ = resize_img(q_img)

        q_des, q_hist = extract_desc(q_img_r)

        if q_des is None:
            print(f"  [AVISO] sem SIFT em {qname}")
            continue

        q_box  = (0, 0, q_img_r.shape[1], q_img_r.shape[0])

        ranked = search(q_des, q_hist, q_box, index)

        p1 = precision_at_k(ranked, q_cat, 1)
        p5 = precision_at_k(ranked, q_cat, 5)
        ap = average_precision(ranked, q_cat)

        metrics[qname] = {
            'P@1':p1,
            'P@5':p5,
            'AP':ap,
            'top1':ranked[0]['img'],
            'cat':q_cat
        }

        print(f"\n  Query {qname}  (cat={q_cat})")
        print(f"    Top-5 : {[r['img'] for r in ranked[:5]]}")
        print(f"    Cats  : {[GT.get(r['img'],'?') for r in ranked[:5]]}")
        print(f"    P@1={p1:.2f}  P@5={p5:.2f}  AP={ap:.2f}")

        save_result_fig(q_img_r, qname, ranked, q_cat)

    map_score = float(np.mean([m['AP']  for m in metrics.values()]))
    mp5       = float(np.mean([m['P@5'] for m in metrics.values()]))

    print(f"\n{'─'*55}")
    print(f"  mAP = {map_score:.4f}   Mean P@5 = {mp5:.4f}")
    print(f"{'─'*55}")

    save_metrics_fig(metrics, map_score, mp5)

    with open(os.path.join(PATH_RESULTS,'metrics.json'),'w') as f:
        json.dump(
            {
                'metrics':metrics,
                'mAP':map_score,
                'MeanP5':mp5
            },
            f,
            indent=2
        )

    return metrics, map_score, mp5

if __name__ == '__main__':
    main()