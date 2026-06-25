from namegen.dataset import make_dataset
from namegen.tokenizer import CharTokenizer


def test_make_dataset_shapes():
    t = CharTokenizer(["ab", "abc"])
    batch = make_dataset(["ab", "abc"], t)
    assert batch.features.shape == (2, 4)  # n × (max_len + 1)
    assert batch.labels.shape == (2, 4)


def test_features_start_with_padding():
    t = CharTokenizer(["ab"])
    batch = make_dataset(["ab"], t)
    assert batch.features[0, 0] == 0


def test_labels_masked_past_word_boundary():
    t = CharTokenizer(["a", "abc"])
    batch = make_dataset(["a", "abc"], t)
    # "a" is shorter than max_len=3, positions 2+ should be -1
    assert (batch.labels[0, 2:] == -1).all()
