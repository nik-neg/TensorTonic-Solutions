import numpy as np

def positional_encoding(seq_length: int, d_model: int) -> np.ndarray:
    """
    Generate sinusoidal positional encodings.
    """
    # Your code here
    m = np.ndarray((seq_length, d_model))
    
    for row in range(len(m)):
        values = m[row]
        new_values = []
        for i in range(len(values)):
            if i % 2 == 0:
                value = np.sin(row / (10000**(2*i/d_model)))
            else:
                 value = np.cos(row / (10000**(2*i/d_model)))
            
            new_values.append(value)
        m[row] = new_values
    return m
        