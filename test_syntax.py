def func():
    p_low = 0.5
    p_high = 0.15
    if p_low < 0.1:
        value = 1
    elif p_high < 0.2:
        value = 2
    else:
        value = 3
    return value
