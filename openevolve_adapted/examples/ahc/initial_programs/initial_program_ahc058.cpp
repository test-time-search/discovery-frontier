#include <iostream>

int main() {
    int n, l, t;
    long long k;
    std::cin >> n >> l >> t >> k;
    for (int i = 0; i < n; ++i) {
        long long a;
        std::cin >> a;
    }
    for (int i = 0; i < l; ++i) {
        for (int j = 0; j < n; ++j) {
            long long c;
            std::cin >> c;
        }
    }
    for (int turn = 0; turn < t; ++turn) {
        std::cout << -1 << "\n";
    }
    return 0;
}
