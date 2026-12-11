# Shared Dataset Organization

This dataset uses a **shared-data organization** in which the same `.npz` files can be used by more than one experimental split.

## Dataset Mapping

| Temporal Train | Temporal Test | Subject Split |
| -------------- | ------------- | ------------- |
| `C1 S1 a`      | `C1 S1 b`     | Subject Train |
| `C1 S2 a`      | `C1 S2 b`     | Subject Train |
| `C1 S3 a`      | `C1 S3 b`     | Subject Train |
| `C1 S5 a`      | `C1 S5 b`     | Subject Train |
| `C2 S1 a`      | `C2 S1 b`     | Subject Train |
| `C2 S2 a`      | `C2 S2 b`     | Subject Train |
| `C2 S4 a`      | `C2 S4 b`     | Subject Train |
| `C2 S5 a`      | `C2 S5 b`     | Subject Train |
| `C1 S4 a`      | `C1 S4 b`     | Subject Test  |
| `C2 S3 a`      | `C2 S3 b`     | Subject Test  |

Here:

* `C1`, `C2` identify the class/condition.
* `S1`–`S5` identify the subject/session.
* `a` and `b` identify the corresponding data portions.
* The same underlying `.npz` file may participate in different experimental splits.

---

# Shared File Organization

The shared representation uses two common directories:

```text
train_set/
test_set/
```

The files are placed according to the split transformation described below.

## Transform to Shared Representation

Starting from the original subject-based organization, move the following files.

### Subject Train files

```bash
mv test_set/c1s01_b.npz train_set/
mv test_set/c1s02_b.npz train_set/
mv test_set/c1s03_b.npz train_set/
mv test_set/c1s05_b.npz train_set/

mv test_set/c2s01_b.npz train_set/
mv test_set/c2s02_b.npz train_set/
mv test_set/c2s04_b.npz train_set/
mv test_set/c2s05_b.npz train_set/
```

### Subject Test files

```bash
mv train_set/c1s04_a.npz test_set/
mv train_set/c2s03_a.npz test_set/
```

After this transformation, the shared representation corresponds to the mapping in the table above.

---

# Restore the Original Organization

If a workflow requires the original directory arrangement, the transformation can be reversed.

### Restore Subject Train files

```bash
mv train_set/c1s01_b.npz test_set/
mv train_set/c1s02_b.npz test_set/
mv train_set/c1s03_b.npz test_set/
mv train_set/c1s05_b.npz test_set/

mv train_set/c2s01_b.npz test_set/
mv train_set/c2s02_b.npz test_set/
mv train_set/c2s04_b.npz test_set/
mv train_set/c2s05_b.npz test_set/
```

### Restore Subject Test files

```bash
mv test_set/c1s04_a.npz train_set/
mv test_set/c2s03_a.npz train_set/
```

---

# Recommended Workflow

For experiments, treat the **shared representation as the canonical dataset organization**.

When a method expects the original subject/temporal directory structure:

1. Transform the shared representation into the required layout.
2. Run the experiment.
3. Restore the shared representation afterward.

This keeps the file organization consistent while allowing the same underlying dataset entries to be associated with the appropriate experimental splits.

---

# Verify the Organization

To inspect the current `.npz` files:

```bash
find train_set test_set -type f -name "*.npz" | sort
```

To verify a particular file:

```bash
ls -lh train_set/c1s01_b.npz
ls -lh test_set/c1s04_a.npz
```

The transformations above are reversible, so the shared representation can be converted back to the original organization whenever required.

