# Reference data

The mixed-elliptic benchmarks are validated against stored P1 finite-element
reference solutions. They total about **370 MB**, so they are deliberately
**not** tracked in the git tree — `data/reference/` is in `.gitignore`.

```
data/reference/
├── isotropic/      periodic coefficient   K_per = 3 + cos(2πx₁/ε)cos(2πx₂/ε)   (~155 MB)
└── anisotropic/    diagonal coefficient   K_diag = 1/(2 + 1.6 sin(2π(x₁−x₂)/ε)) (~219 MB)
```

The directory names are historical; the loader accepts both the directory names
and the names used in the paper:

| Paper | `load_fem_reference(...)` | Directory |
|---|---|---|
| periodic coefficient | `"periodic"` or `"isotropic"` | `isotropic/` |
| diagonally oscillating | `"diagonal"` or `"anisotropic"` | `anisotropic/` |
