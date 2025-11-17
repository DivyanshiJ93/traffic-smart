import numpy as np
from PIL import Image, ImageDraw, ImageFont

def render_frame(distance, speed, sign_name, frame_size=(400, 200)):
    """
    Draw a simple visualization:
    - car on left
    - sign on right, closer as distance shrinks
    - speed text
    """

    w, h = frame_size
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

    # Draw road
    road_y = h // 2
    draw.line((0, road_y, w, road_y), fill="black", width=3)

    # Car position always on left
    car_x = 50
    car_y = road_y
    draw.rectangle((car_x - 10, car_y - 10, car_x + 10, car_y + 10), fill="blue")

    # Sign position depends on distance
    # Distance 100 → far right
    # Distance 0 → next to car
    sign_x = int(50 + (distance / 100) * (w - 100))
    if sign_x < 80:  # prevent overlap
        sign_x = 80

    draw.ellipse((sign_x - 15, car_y - 15, sign_x + 15, car_y + 15), fill="red")

    # Write sign name
    draw.text((sign_x - 20, car_y - 40), sign_name, fill="black")

    # Display speed
    draw.text((10, 10), f"Speed: {int(speed)}", fill="black")

    return img
