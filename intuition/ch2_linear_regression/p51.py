def step(position, slope, step_size):
    # slope>0  向右是上坡  应该向左  position-
    # slope<0  向右是下坡  应该向右  position+
    new_position = position - slope * step_size
    return new_position
