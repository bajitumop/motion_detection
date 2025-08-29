def get_hamming_distance(number1, number2):
    xor_result = number1 ^ number2
    hamming_distance = 0

    while xor_result:
        hamming_distance += 1
        xor_result = xor_result & (xor_result - 1)

    return hamming_distance
