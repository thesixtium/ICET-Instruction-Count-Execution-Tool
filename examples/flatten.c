static int square(int x) {
    return x * x;
}

static int add_and_square(int a, int b) {
    int s = a + b;
    return square(s);
}

int entry(void) {
    int total = 0;
    for (int i = 0; i < 4; i++) {
        total = total + add_and_square(i, 1);
    }
    return total;
}