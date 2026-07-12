int dowhile_sum(int n) {
    int total = 0;
    int i = 0;
    do {
        total += i;
        i++;
    } while (i < n);
    return total;
}
