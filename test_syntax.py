# Thresholds for syntax test
_THRESHOLD_LOW = 0.1
_THRESHOLD_HIGH = 0.2

def func():
    p_low = 0.5
    p_high = 0.15
    if p_low < _THRESHOLD_LOW:
        value = 1
    elif p_high < _THRESHOLD_HIGH:
        value = 2
    else:
        value = 3
    return value
