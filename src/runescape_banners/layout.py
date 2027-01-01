"""The fixed measurements every banner shares, in output pixels."""

WIDTH, HEIGHT = 3840, 1968

# Cloth: left and right edge, where the sides end, and the tip of the point.
LEFT, RIGHT, SIDE_END, TIP = 214, 802, 1578, 1652
CENTRE = (LEFT + RIGHT) / 2
HALF = (RIGHT - LEFT) / 2

# Symbol: centre point, and the longest side it is scaled to.
SYMBOL_X, SYMBOL_Y, SYMBOL_SIZE = 508, 838, 440
