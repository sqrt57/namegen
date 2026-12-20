from namegen.dataset import make_batch, split_names
from namegen.tokenizer import CharTokenizer


def test_make_batch_shapes():
    t = CharTokenizer(["ab", "abc"])
    batch = make_batch(["ab", "abc"], t)
    assert batch.features.shape == (2, 4)  # n × (max_len + 1)
    assert batch.labels.shape == (2, 4)


def test_features_start_with_padding():
    t = CharTokenizer(["ab"])
    batch = make_batch(["ab"], t)
    assert batch.features[0, 0] == 0


def test_labels_masked_past_word_boundary():
    t = CharTokenizer(["a", "abc"])
    batch = make_batch(["a", "abc"], t)
    # "a" is shorter than max_len=3, positions 2+ should be -1
    assert (batch.labels[0, 2:] == -1).all()


def test_split_names_no_overlap():
    names = [f"name{i}" for i in range(100)]
    train, test = split_names(names, train_frac=0.9, seed=42)
    assert len(set(train) & set(test)) == 0


def test_split_names_size():
    names = [f"name{i}" for i in range(100)]
    train, test = split_names(names, train_frac=0.9, seed=42)
    assert len(train) + len(test) == len(names)
    assert abs(len(test) / len(names) - 0.1) < 0.01


def test_split_names_reproducible():
    names = [f"name{i}" for i in range(100)]
    train1, test1 = split_names(names, seed=42)
    train2, test2 = split_names(names, seed=42)
    assert train1 == train2
    assert test1 == test2


def test_split_names_different_seeds():
    names = [f"name{i}" for i in range(100)]
    train1, _ = split_names(names, seed=42)
    train2, _ = split_names(names, seed=99)
    assert train1 != train2
