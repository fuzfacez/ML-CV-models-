import cv2
import numpy as np

# Загрузка видео
cap = cv2.VideoCapture('b_video.mp4')

# Загрузка шаблона (шарика с номером 2)
template = cv2.imread('template_2.png', cv2.IMREAD_UNCHANGED)
template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
template_w, template_h = template_gray.shape[::-1]  # Размер шаблона

# Обработка каждого кадра
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Преобразуем кадр в черно-белый формат
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Поиск совпадений шаблона в кадре
    result = cv2.matchTemplate(gray_frame, template_gray, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

    # Если совпадение найдено (порог 0.8, можно подкорректировать)
    threshold = 0.8
    if max_val >= threshold:
        top_left = max_loc  # Верхний левый угол совпадения
        bottom_right = (top_left[0] + template_w, top_left[1] + template_h)

        # Центр шарика
        center_x = top_left[0] + template_w // 2
        center_y = top_left[1] + template_h // 2
        radius = max(template_w, template_h) // 2

        # Закрасим найденный шарик красным цветом
        cv2.circle(frame, (center_x, center_y), radius, (0, 0, 255), -1)

    # Отображение текущего кадра
    cv2.imshow('Video with Red Ball', frame)

    # Выход по нажатию 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
