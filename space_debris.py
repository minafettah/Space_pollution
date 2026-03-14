import cv2

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Webcam açılamadı. Lütfen webcam bağlı ve serbest mi kontrol edin.')
        return

    window_name = 'Space Debris Detection System'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Kare okunamadı, çıkılıyor...')
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
            _, thresh = cv2.threshold(blur, 90, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            debris_count = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 150:
                    continue

                # Çok büyük nesneleri atla (insan, yüzey vb.). Sadece küçük "çöp" alanları.
                if area > 5000:
                    continue

                x, y, w, h = cv2.boundingRect(cnt)
                if w < 8 or h < 8:
                    continue

                aspect = float(w) / float(h) if h != 0 else 1.0
                # Çok uzun ince insan/kol bacak şeklini filtrele
                if aspect < 0.25 or aspect > 3.0:
                    continue

                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                if hull_area == 0:
                    continue

                solidity = float(area) / hull_area
                # Çok boş, düzensiz geniş insan konturları değil
                if solidity < 0.25:
                    continue

                perimeter = cv2.arcLength(cnt, True)
                if perimeter == 0:
                    continue

                circularity = 4 * 3.14159 * area / (perimeter * perimeter)
                # Çok ince uzun veya çok düz hatlı şekillerden ziyade küçük atık şeklinde
                if circularity < 0.01:
                    continue

                debris_count += 1
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, 'Debris', (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

            cv2.putText(frame, f'Detected Space Debris: {debris_count}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
