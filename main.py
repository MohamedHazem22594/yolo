import cv2
from detect import get_frame_and_ball
from depth import get_depth

while True:
    frame, ball_center = get_frame_and_ball()

    if frame is None:
        continue

    depth_map = get_depth(frame)

    if ball_center:
        cx, cy = ball_center

        depth_value = depth_map[cy, cx]

        cv2.putText(frame,
                    f"Depth: {depth_value:.2f}",
                    (cx+10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2)

        print("Ball:", cx, cy, depth_value)

    cv2.imshow("Main System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()