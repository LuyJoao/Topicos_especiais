import cv2

def get_coordinates(image_path):
    # Carrega a imagem
    img = cv2.imread(image_path)
    if img is None:
        print(f"Erro ao carregar a imagem em: {image_path}")
        return

    # --- SOLUÇÃO PARA JANELA GRANDE ---
    # Cria uma janela que pode ser redimensionada
    cv2.namedWindow("Selecione o Objeto", cv2.WINDOW_NORMAL)
    
    # Redimensiona a janela para um tamanho razoável (ex: 800x600)
    # Mas a imagem interna mantém a resolução original para as coordenadas serem precisas
    cv2.resizeWindow("Selecione o Objeto", 800, 1000)

    print("\n--- SELETOR DE COORDENADAS ---")
    print("1. Use o MOUSE para desenhar um retângulo sobre o objeto.")
    print("2. Pressione ENTER ou ESPAÇO para confirmar.")
    print("3. Pressione 'c' para cancelar.")
    
    # Abre a janela de seleção
    roi = cv2.selectROI("Selecione o Objeto", img, fromCenter=False, showCrosshair=True)
    
    x, y, w, h = roi
    
    if w > 0 and h > 0:
        print(f"\nCoordenadas encontradas:")
        print(f"x: {x}, y: {y}, w: {w}, h: {h}")
        print(f"BBox para o código: ({x}, {y}, {w}, {h})")
        
        # Salva o recorte
        crop = img[y:y+h, x:x+w]
        nome_saida = "query_" + image_path.split("/")[-1]
        cv2.imwrite(nome_saida, crop)
        print(f"Recorte salvo como: {nome_saida}")
    else:
        print("\nSeleção cancelada.")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Verifique se o caminho está correto de acordo com sua pasta
    caminho = "cbir_project/cbir_project/data/queries/query_doc_05.png"
    get_coordinates(caminho)
