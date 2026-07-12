int compute(int a, int b) {
    int c = a + b;
    int d = c * 2;
    if (d > 10) {
        d = d - 1;
    } else {
        d = d + 1;
    }
    return d;
}
