# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The classical encoders of time series, spectra, images and text."""

import pickle
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import stats
from sklearn import base as sklearn_base
from sklearn import exceptions

import lazy
from lazy import _steps
from lazy import encoders
from lazy.encoders import _pretrained

RNG = np.random.default_rng(0)
ITEMS = {
    "time": [RNG.normal(size=n).cumsum() for n in (40, 7, 128, 1, 33)],
    "spectrum": [
        1.0 + 0.3 * np.sin(np.linspace(0, 6, n)) + 0.05 * RNG.normal(size=n)
        for n in (40, 7, 128, 1, 33)
    ],
    "image": [
        RNG.uniform(size=(h, w, 3)) for h, w in ((9, 12), (1, 1), (20, 5))
    ],
    "text": ["A lazy model, frozen.", "", "42 rows of context", "CONTEXT"],
}


CLASSICAL = [
    name
    for name, cls in encoders.ENCODERS.items()
    if not issubclass(cls, _pretrained.PretrainedEncoder)
]


@pytest.mark.parametrize("name", CLASSICAL)
def test_every_registered_encoder_meets_the_contract(name, tmp_path):
    encoder = encoders.get_encoder(name)
    items = ITEMS[encoder.modality]
    embeddings = encoder.fit_transform(items)
    names = encoder.get_feature_names_out()
    assert embeddings.shape == (len(items), len(names))
    assert len(set(names)) == len(names)
    # A row depends on its own item alone, and the cache gives it back.
    alone = sklearn_base.clone(encoder).set_params(batch_size=1, cache=tmp_path)
    for _ in range(2):
        np.testing.assert_array_equal(
            alone.fit(items[:1]).transform(items), embeddings
        )


def test_the_time_statistics_agree_with_direct_computations():
    series = ITEMS["time"][0]
    row = dict(
        zip(
            lazy.time.STATISTICS,
            lazy.time.Statistics().fit_transform([series])[0],
            strict=True,
        )
    )
    time = np.arange(series.size)
    centred = series - series.mean()
    expected = {
        "mean": series.mean(),
        "std": series.std(),
        "min": series.min(),
        "q25": np.quantile(series, 0.25),
        "median": np.median(series),
        "q75": np.quantile(series, 0.75),
        "max": series.max(),
        "skewness": stats.skew(series),
        "kurtosis": stats.kurtosis(series),
        "slope": np.polyfit(time, series, 1)[0],
        "autocorrelation": centred[:-1] @ centred[1:] / (centred @ centred),
        "roughness": np.abs(series[1:] - series[:-1]).mean(),
        "length": series.size,
    }
    assert row == pytest.approx(expected, rel=1e-10)


def test_a_series_too_short_or_constant_for_a_statistic_gives_zero():
    series = [[3.0], [2.0, 2.0, 2.0]]
    encoder = lazy.time.Statistics().fit(series)
    rows = dict(
        zip(encoder.get_feature_names_out(), encoder.transform(series).T)
    )
    np.testing.assert_array_equal(rows["time_statistics_mean"], [3, 2])
    for name in ("std", "skewness", "kurtosis", "slope", "autocorrelation"):
        np.testing.assert_array_equal(rows[f"time_statistics_{name}"], 0)
    np.testing.assert_array_equal(rows["time_statistics_roughness"], 0)
    spectrum = lazy.time.PowerSpectrum().fit_transform(series)
    np.testing.assert_array_equal(spectrum[:, :-2], 0)
    np.testing.assert_array_equal(spectrum[:, -2:], [[3, 0], [2, 0]])


def test_a_constant_series_with_rounding_residue_is_still_constant():
    series = [[0.1] * 7]  # 0.1 - mean(0.1, ...) is not exactly 0.
    rows = lazy.time.Statistics().fit_transform(series)
    np.testing.assert_array_equal(rows[0, 7:12], 0)
    spectrum = lazy.time.PowerSpectrum().fit_transform(series)[0]
    np.testing.assert_array_equal(np.delete(spectrum, -2), 0)


def test_values_that_are_not_finite_are_dropped_from_a_series():
    gappy = [1.0, np.nan, 4.0, np.inf, 2.0, 8.0]
    for encoder in (lazy.time.Statistics(), lazy.time.PowerSpectrum()):
        np.testing.assert_array_equal(
            encoder.fit_transform([gappy]),
            encoder.transform([[1.0, 4.0, 2.0, 8.0]]),
        )


def test_a_masked_series_is_read_without_its_mask_so_is_not_missing():
    masked = np.ma.array([1.0, 2.0], mask=[True, True])
    encoder = lazy.time.Statistics()
    np.testing.assert_array_equal(
        encoder.fit_transform([masked]), encoder.transform([[1.0, 2.0]])
    )


def test_a_spectrum_of_two_dimensions_is_refused():
    with pytest.raises(ValueError, match="one-dimensional"):
        lazy.spectrum.Statistics().fit_transform([[[1.0, 2.0]], [1.0]])


def test_time_encoders_refuse_ragged_text_3d_and_mismatched_channels():
    for encoder in (lazy.time.Statistics(), lazy.time.PowerSpectrum()):
        with pytest.raises(ValueError, match="shape"):
            encoder.fit_transform([np.ones((2, 2, 2))])
        with pytest.raises(ValueError, match="n_channels"):
            encoder.fit_transform([[[1.0, 2.0]], [1.0]])
        for bad in ([[1.0, 2.0], [3.0]], ["not-a-number"], [["a", "b"]]):
            with pytest.raises(ValueError, match="shape"):
                encoder.fit_transform([bad])


@pytest.mark.parametrize(
    "gone",
    [
        [np.nan, np.inf],
        np.full(4, np.nan),
        np.array([]),
        [None, None],
        pd.Series([np.nan] * 3),
        np.array([np.nan, np.nan], dtype=object),
        pd.array([pd.NA, pd.NA], dtype="Float64"),
        [pd.NA, pd.NA],
    ],
)
def test_a_series_with_no_finite_value_is_a_missing_item(gone):
    series = [np.arange(5.0), gone, [3.0, 1.0, 2.0]]
    for encoder in (
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(),
        lazy.spectrum.Statistics(),
    ):
        rows = encoder.fit_transform(series)
        assert np.isnan(rows[1]).all()
        np.testing.assert_array_equal(
            rows, encoder.transform([series[0], None, series[2]])
        )


@pytest.mark.parametrize("length", [64, 100, 1000])
def test_a_sine_has_its_power_in_its_octave_whatever_the_length(length):
    # 0.1 cycles per sample is in octave 2: (1/16, 1/8].
    cycles = round(0.1 * length)
    series = np.sin(2 * np.pi * cycles * np.arange(length) / length)
    row = lazy.time.PowerSpectrum(n_octaves=4).fit_transform([series])[0]
    expected = [0, 0, 1, 0, cycles / length, 0, np.sqrt(0.5)]
    np.testing.assert_allclose(row, expected, atol=1e-12)


def test_the_shares_are_shares_of_the_variance_up_to_the_nyquist_frequency():
    # Two parts of variance 1 each: at 1/2 and at 1/8 cycles per sample.
    t = np.arange(64)
    series = (-1.0) ** t + np.sqrt(2) * np.sin(2 * np.pi * t / 8)
    row = lazy.time.PowerSpectrum(n_octaves=3).fit_transform([series])[0]
    np.testing.assert_allclose(row[:3], [0.5, 0, 0.5], atol=1e-12)


def test_the_shares_of_the_octaves_sum_to_one_and_the_last_takes_the_rest():
    series = ITEMS["time"][2]
    fine = lazy.time.PowerSpectrum(n_octaves=6).fit_transform([series])[0]
    coarse = lazy.time.PowerSpectrum(n_octaves=2).fit_transform([series])[0]
    assert fine[:6].sum() == pytest.approx(1)
    np.testing.assert_allclose(coarse[:2], [fine[0], fine[1:6].sum()])
    np.testing.assert_array_equal(coarse[2:], fine[6:])


def test_the_spectrum_keeps_the_mean_and_the_scale_its_shares_remove():
    series = ITEMS["time"][0]
    spectrum = lazy.time.PowerSpectrum().fit(ITEMS["time"])
    names = list(spectrum.get_feature_names_out())
    row, moved = spectrum.transform([series, 3 * series + 5])
    np.testing.assert_allclose(moved[:-2], row[:-2], atol=1e-12)
    np.testing.assert_allclose(row[-2:], [series.mean(), series.std()])
    np.testing.assert_allclose(moved[-2:], 3 * row[-2:] + [5, 0])
    assert names[-2:] == [
        "time_powerspectrum_mean",
        "time_powerspectrum_scale",
    ]


def test_deprecated_time_spectrum_aliases_warn_and_clone():
    with pytest.warns(FutureWarning, match=r"lazy 0\.12") as warnings_seen:
        legacy = lazy.time.Spectrum(n_octaves=4)
    assert "PowerSpectrum" in str(warnings_seen[0].message)
    with pytest.warns(FutureWarning, match=r"lazy 0\.12"):
        cloned = sklearn_base.clone(legacy)
    assert isinstance(legacy, lazy.time.PowerSpectrum)
    assert cloned.get_params() == legacy.get_params()
    np.testing.assert_allclose(
        legacy.fit_transform(ITEMS["time"]),
        lazy.time.PowerSpectrum(n_octaves=4).fit_transform(ITEMS["time"]),
    )
    with pytest.warns(FutureWarning, match=r"lazy 0\.12") as by_name_warns:
        by_name = encoders.get_encoder("time_spectrum", n_octaves=3)
    assert "time_power_spectrum" in str(by_name_warns[0].message)
    assert type(by_name) is lazy.time.PowerSpectrum
    assert by_name.n_octaves == 3


def test_the_image_statistics_agree_with_direct_computations():
    image = ITEMS["image"][0]
    encoder = lazy.image.Statistics().fit([image])
    row = dict(
        zip(encoder.get_feature_names_out(), encoder.transform([image])[0])
    )
    green = image[:, :, 1]
    steps = np.concatenate(
        [np.diff(green, axis=0).ravel(), np.diff(green, axis=1).ravel()]
    )
    assert row["image_statistics_mean1"] == pytest.approx(green.mean())
    assert row["image_statistics_std1"] == pytest.approx(green.std())
    assert row["image_statistics_q751"] == pytest.approx(
        np.quantile(green, 0.75)
    )
    assert row["image_statistics_max2"] == image[:, :, 2].max()
    assert row["image_statistics_gradient1"] == pytest.approx(
        np.abs(steps).mean()
    )


def test_pixels_average_whole_blocks_and_keep_the_mean_of_any_image():
    image = RNG.uniform(size=(6, 8, 2))
    small = lazy.image.Pixels(size=2, n_channels=2).fit_transform([image])
    blocks = image.reshape(2, 3, 2, 4, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(small[0], blocks.ravel())
    for odd in (*ITEMS["image"], np.ones((1, 1, 3))):
        thumbnail = lazy.image.Pixels(size=4).fit_transform([odd])[0]
        np.testing.assert_allclose(
            thumbnail.reshape(16, 3).mean(axis=0), odd.mean(axis=(0, 1))
        )


@pytest.mark.parametrize("name", ["image_statistics", "image_pixels"])
def test_a_file_a_pillow_image_and_their_array_give_the_same_row(
    name, tmp_path
):
    array = RNG.integers(0, 256, size=(6, 5, 3), dtype=np.uint8)
    path = tmp_path / "image.png"
    Image.fromarray(array).save(path)
    encoder = encoders.get_encoder(name).fit([array])
    grey = encoders.get_encoder(name, n_channels=1)
    with Image.open(path) as image:
        rows = encoder.transform([array, str(path), path, image])
        # A grey image is the same file read with one channel.
        np.testing.assert_array_equal(
            grey.fit_transform([path]),
            grey.transform([np.asarray(image.convert("L"))]),
        )
    np.testing.assert_array_equal(rows[1:], rows[:1].repeat(3, axis=0))


def _palette():
    """A Pillow image of a palette of one colour, red."""
    image = Image.new("P", (4, 4))
    image.putpalette([255, 0, 0] * 256)
    return image


@pytest.mark.parametrize("encoder", [lazy.image.Statistics, lazy.image.Pixels])
@pytest.mark.parametrize(
    ("first", "channels"),
    [
        (np.ones((5, 4)), 1),
        (np.ones((5, 4, 1)), 1),
        (np.ones((5, 4, 4)), 4),
        (np.ones((5, 4, 5)), 5),
        (Image.new("L", (4, 5)), 3),
        (Image.new("I;16", (4, 5)), 1),
        (Image.new("RGBA", (4, 5)), 3),
        (_palette(), 3),
        (None, 3),
    ],
)
def test_without_n_channels_the_first_image_sets_them(encoder, first, channels):
    items = [None, first]
    inferred = encoder().fit(items)
    given = encoder(n_channels=channels).fit(items)
    assert inferred.n_channels is None
    assert inferred.n_channels_ == channels
    np.testing.assert_array_equal(
        inferred.transform(items), given.transform(items)
    )
    assert list(inferred.get_feature_names_out()) == list(
        given.get_feature_names_out()
    )


def _image_files(tmp_path):
    """A grey and an RGB file, of the same grey, in a column of three."""
    grey, rgb = tmp_path / "grey.png", tmp_path / "rgb.png"
    values = np.arange(48, dtype=np.uint8).reshape(6, 8) * 5
    Image.fromarray(values, "L").save(grey)
    Image.fromarray(np.repeat(values[:, :, None], 3, axis=2)).save(rgb)
    return [grey, rgb, rgb]


@pytest.mark.parametrize("augmented", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_without_n_channels_8_bit_files_read_as_rgb_in_any_order(
    tmp_path, augmented, reverse
):
    files = _image_files(tmp_path)
    files = files[::-1] if reverse else files
    frame = pd.DataFrame({"x": files})
    rows = {}
    for channels in (None, 3):
        steps = [lazy.augment.Dihedral()] if augmented else []
        encoder = lazy.image.Statistics(n_channels=channels)
        tabularizer = lazy.Tabularizer({"x": [*steps, encoder]}, n_columns=None)
        rows[channels] = tabularizer.fit_transform(frame)
    # As main's default, n_channels=3, read them.
    assert rows[None].shape == (3, 24)
    np.testing.assert_array_equal(rows[None], rows[3])


@pytest.mark.parametrize("encoder", [lazy.image.Statistics, lazy.image.Pixels])
def test_without_n_channels_a_channels_first_array_is_refused(encoder):
    with pytest.raises(ValueError, match="looks like"):
        encoder().fit([np.ones((3, 32, 32))])


def test_an_image_unlike_the_first_says_how_to_set_n_channels():
    encoder = lazy.image.Statistics().fit([np.ones((5, 4, 4))])
    with pytest.raises(ValueError, match="set n_channels to the images'"):
        encoder.transform([np.ones((5, 4, 3))])


@pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.float32])
def test_an_image_of_more_than_8_bits_keeps_its_values(dtype, tmp_path):
    array = (np.arange(48).reshape(6, 8) * 1000.5).astype(dtype)
    path = tmp_path / "image.tif"
    Image.fromarray(array).save(path)
    encoder = lazy.image.Pixels(size=2, n_channels=1)
    rows = encoder.fit_transform([path, array])
    np.testing.assert_array_equal(rows[0], rows[1])
    with pytest.raises(ValueError, match="set n_channels=1"):
        lazy.image.Pixels(n_channels=3).fit_transform([path])


def test_palette_images_are_cached_by_their_colours(tmp_path):
    images = []
    for colour in ([255, 0, 0], [0, 0, 255]):
        image = Image.new("P", (4, 4))
        image.putpalette(colour * 256)
        images.append(image)
    encoder = lazy.image.Statistics(cache=tmp_path)
    np.testing.assert_array_equal(
        encoder.fit_transform(images)[:, :3], [[255, 0, 0], [0, 0, 255]]
    )
    np.testing.assert_array_equal(
        encoder.transform(images[::-1])[:, :3], [[0, 0, 255], [255, 0, 0]]
    )


def test_a_numpy_integer_parameter_is_cached_as_its_python_value(tmp_path):
    numpy = lazy.image.Pixels(size=np.int64(2), cache=tmp_path)
    python = lazy.image.Pixels(size=2, cache=tmp_path)
    assert numpy._cache_identity() == python._cache_identity()
    np.testing.assert_array_equal(
        numpy.fit_transform(ITEMS["image"]),
        python.fit_transform(ITEMS["image"]),
    )


def test_a_file_is_cached_by_its_content_not_by_its_path(tmp_path):
    path = tmp_path / "image.png"
    encoder = lazy.image.Statistics(cache=tmp_path / "cache")
    rows = []
    for value in (10, 200):
        Image.fromarray(np.full((4, 4, 3), value, dtype=np.uint8)).save(path)
        rows.append(encoder.fit_transform([path])[0, 0])
    assert rows == [10, 200]


@pytest.mark.parametrize(
    ("image", "params", "message"),
    [
        (np.ones((4, 4)), {"n_channels": 3}, "as n_channels says"),
        (np.ones((4, 4, 3, 1)), {}, "as n_channels says"),
        (
            np.where(np.eye(4)[..., None], np.nan, np.ones((4, 4, 3))),
            {},
            "all of them finite",
        ),
        (Image.new("RGB", (4, 4)), {"n_channels": 2}, "1, 3 or 4 channels"),
    ],
)
def test_what_is_no_image_of_n_channels_is_refused(image, params, message):
    with pytest.raises(ValueError, match=message):
        lazy.image.Pixels(**params).fit_transform([image])


@pytest.mark.parametrize("encoder", [lazy.image.Statistics, lazy.image.Pixels])
@pytest.mark.parametrize(
    "gone", [np.full((4, 4, 3), np.nan), np.ones((0, 4, 3)), np.array([])]
)
def test_an_image_with_no_finite_value_is_a_missing_item(encoder, gone):
    image = np.random.default_rng(0).random((4, 4, 3))
    rows = encoder().fit_transform([image, gone])
    assert np.isnan(rows[1]).all()
    np.testing.assert_array_equal(rows, encoder().fit_transform([image, None]))


def test_an_image_of_the_wrong_shape_is_refused_though_it_has_no_value():
    with pytest.raises(ValueError, match="as n_channels says"):
        lazy.image.Pixels().fit_transform([np.ones(5)])


@pytest.mark.parametrize("encoder", [lazy.text.Statistics, lazy.text.Hashing])
def test_an_empty_list_is_a_missing_text_and_an_empty_string_a_text(encoder):
    rows = encoder().fit_transform(["abc", [], ""])
    np.testing.assert_array_equal(np.isnan(rows).all(axis=1), [0, 1, 0])
    with pytest.raises(TypeError, match="must be a str"):
        encoder().fit_transform(["abc", [1.0]])


def test_the_text_statistics_count_characters_and_words():
    rows = lazy.text.Statistics().fit_transform(["Ab ab 1,2 X", "", " \n"])
    expected = [11, 4, 2, 3 / 4, 2 / 11, 2 / 11, 1 / 11, 3 / 11]
    np.testing.assert_allclose(rows[0], expected)
    np.testing.assert_array_equal(rows[1], 0)
    np.testing.assert_array_equal(rows[2], [2, 0, 0, 0, 0, 0, 0, 1])


def test_hashing_keeps_no_vocabulary_and_gives_rows_of_unit_length():
    texts = ITEMS["text"]
    rows = (
        lazy.text.Hashing(n_features=32).fit(["other words"]).transform(texts)
    )
    np.testing.assert_array_equal(
        rows, lazy.text.Hashing(n_features=32).fit_transform(texts)
    )
    np.testing.assert_allclose(
        np.linalg.norm(rows[:, :-1], axis=1), [1, 0, 1, 1]
    )
    unit = rows[:, :-1]
    assert unit[3] @ unit[2] > unit[3] @ unit[0]  # "CONTEXT" is in "context".


def test_hashing_keeps_the_length_that_scaling_removes():
    """A text written twice has twice the n-grams, so twice the norm."""
    once, twice = lazy.text.Hashing().fit_transform(["galaxy", "galaxy galaxy"])
    np.testing.assert_allclose(twice[:-1], once[:-1])
    assert once[-1] > 0
    assert twice[-1] == pytest.approx(2 * once[-1])


def test_an_item_that_is_no_text_is_refused():
    for encoder in (lazy.text.Statistics(), lazy.text.Hashing()):
        with pytest.raises(TypeError, match="a text must be a str.*bytes"):
            encoder.fit_transform(["text", b"bytes"])


@pytest.mark.parametrize(
    ("encoder", "message"),
    [
        (lazy.time.PowerSpectrum(n_octaves=0), "n_octaves must be a positive"),
        (lazy.spectrum.Statistics(n_bins=-1), "n_bins must be a non-negative"),
        (
            lazy.spectrum.Statistics(n_bins=True),
            "n_bins must be a non-negative",
        ),
        (
            lazy.spectrum.Statistics(n_peaks=-1),
            "n_peaks must be a non-negative",
        ),
        (
            lazy.spectrum.Statistics(n_troughs=1.5),
            "n_troughs must be a non-negative",
        ),
        (lazy.image.Pixels(size=2.5), "size must be a positive"),
        (lazy.image.Statistics(n_channels=True), "n_channels must be a"),
        (lazy.text.Hashing(n_features=0), "n_features"),
        (lazy.text.Hashing(n_features=True), "n_features must be a"),
        (lazy.text.Hashing(analyzer="words"), "analyzer"),
        (lazy.text.Hashing(ngram_range=(3, 2)), "ngram_range"),
    ],
)
def test_a_bad_parameter_of_an_encoder_is_refused_at_fit(encoder, message):
    with pytest.raises(ValueError, match=message):
        encoder.fit(ITEMS[encoder.modality])


# -- the forwards, on torch's autograd graph ----------------------------------


@pytest.mark.parametrize(
    "encoder",
    [
        lazy.image.Pixels(size=3, n_channels=2),
        lazy.image.Statistics(n_channels=2),
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(n_octaves=3),
    ],
    ids=lambda encoder: f"{encoder.modality}_{type(encoder).__name__}",
)
def test_a_forward_gives_what_transform_gives_and_has_gradients(encoder):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    shape = (7, 5, 2) if encoder.modality == "image" else (12,)
    # The second item is constant, which has no spread to scale by.
    items = [rng.normal(size=shape), np.full(shape, 2.5)]
    items += [rng.normal(size=shape).cumsum(axis=0) for _ in range(3)]
    stacked = encoder.fit(items)._stacked(items)
    assert stacked.shape == (5, *shape)
    tensor = torch.tensor(stacked, requires_grad=True)
    embedding = encoder.forward(tensor)
    np.testing.assert_allclose(
        embedding.detach().numpy(), encoder.transform(items), atol=1e-12
    )
    # Weighted: a spectrum's shares sum to 1, so their plain sum has no
    # gradient at all.
    weights = torch.tensor(rng.normal(size=embedding.shape[1]))
    (embedding * weights).sum().backward()
    assert tensor.grad.isfinite().all()
    assert tensor.grad[0].abs().sum() > 1e-6


@pytest.mark.parametrize(
    "encoder", [lazy.image.Pixels(n_channels=1), lazy.time.Statistics()]
)
def test_items_that_do_not_stack_have_no_tensor(encoder):
    sizes = [(4, 4), (4, 5)] if encoder.modality == "image" else [(6,), (7,)]
    items = [np.ones(size) for size in sizes]
    assert encoder.fit(items)._stacked(items) is None
    assert encoder._stacked([np.ones(sizes[0]), None]) is None


@pytest.mark.parametrize("length", [1, 2])
@pytest.mark.parametrize(
    "encoder", [lazy.time.Statistics(), lazy.time.PowerSpectrum()]
)
def test_a_very_short_series_has_a_forward_on_the_graph(encoder, length):
    torch = pytest.importorskip("torch")
    items = [np.array([1.0, -1.0])[:length], np.array([0.5, 2.0])[:length]]
    tensor = torch.tensor(
        encoder.fit(items)._stacked(items), requires_grad=True
    )
    embedding = encoder.forward(tensor)
    np.testing.assert_allclose(
        embedding.detach().numpy(), encoder.transform(items), atol=1e-12
    )
    embedding.sum().backward()
    assert tensor.grad.isfinite().all()


def test_a_series_with_a_gap_has_no_tensor():
    items = [np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0])]
    assert lazy.time.Statistics().fit(items)._stacked(items) is None


def test_an_encoder_of_text_is_a_barrier_and_says_why():
    found = _steps.barrier("notes", lazy.text.Hashing().fit(["a b"]))
    assert "characters" in found.reason
    assert _steps.barrier("curve", lazy.time.Statistics()) is None


def test_stacking_stops_at_the_first_item_that_does_not_fit():
    class Counting(lazy.image.Pixels):
        """Pixels that count the images they read."""

        def _pixels(self, item):
            self.n_read_ = getattr(self, "n_read_", 0) + 1
            return super()._pixels(item)

    encoder = Counting(n_channels=1)
    images = [
        np.ones((4, 4)),
        np.ones((4, 5)),
        np.ones((4, 4)),
        np.ones((4, 4)),
    ]
    assert encoder._stacked(images) is None
    assert encoder.n_read_ == 2


def test_an_encoder_that_declares_a_kind_without_a_forward_is_a_barrier():
    class Declared(lazy.text.Statistics):
        gradient_kind = "differentiable"

    assert _steps.gradient_kind(Declared()) == "barrier"


def test_the_spectrums_peak_is_transforms_when_two_frequencies_tie():
    torch = pytest.importorskip("torch")
    series = np.zeros((1, 16))
    series[0, 3] = 2.0  # An impulse: every frequency holds the same power.
    encoder = lazy.time.PowerSpectrum().fit(series)
    forward = encoder.forward(torch.tensor(series))
    np.testing.assert_allclose(forward.numpy(), encoder.transform(series))


def test_a_forward_refuses_a_tensor_that_stacking_would_not_give():
    torch = pytest.importorskip("torch")
    gappy = torch.tensor([[1.0, float("nan"), 3.0]])
    for encoder in (lazy.time.Statistics(), lazy.time.PowerSpectrum()):
        with pytest.raises(_steps.BarrierError, match="all finite"):
            encoder.forward(gappy)
    assert lazy.time.Statistics()._stacked([np.array([]), np.array([])]) is None
    pixels = lazy.image.Pixels(size=2, n_channels=1).fit([np.ones((4, 4))])
    grey = torch.ones(3, 4, 4, dtype=torch.float64)
    # Images of one channel may come without their axis of channels.
    assert pixels.forward(grey).shape == (3, 4)
    with pytest.raises(_steps.BarrierError, match="with 1 channels"):
        pixels.forward(torch.ones(3, 4, 4, 3, dtype=torch.float64))


def test_spectrum_statistics_features_coverage_and_peaks():
    x = np.linspace(0.0, 1.0, 200)
    emission_peak = 3.0 * np.exp(-0.5 * ((x - 0.3) / 0.015) ** 2)
    absorption_trough = -2.2 * np.exp(-0.5 * ((x - 0.72) / 0.015) ** 2)
    spectrum = 1.0 + 0.4 * x + emission_peak + absorption_trough
    constant = np.full(20, 2.5)
    two_points = np.array([1.0, 3.0])
    one_valid = np.array([np.nan, 4.0, np.inf, np.nan])
    gappy = spectrum.copy()
    gappy[:13] = np.nan
    gappy[50:55] = np.inf
    gappy[-13:] = np.nan
    encoder = lazy.spectrum.Statistics().fit([spectrum])
    rows = encoder.transform([spectrum, constant, two_points, one_valid, gappy])
    assert rows.shape == (5, 60)
    assert np.isfinite(rows).all()
    by_name = dict(zip(encoder.get_feature_names_out(), rows[0], strict=True))
    assert by_name["spectrum_statistics_valid_frac"] == pytest.approx(1.0)
    assert by_name["spectrum_statistics_peak0_position"] == pytest.approx(
        0.3, abs=0.02
    )
    assert by_name["spectrum_statistics_trough0_position"] == pytest.approx(
        0.72, abs=0.02
    )
    gappy_by_name = dict(
        zip(encoder.get_feature_names_out(), rows[4], strict=True)
    )
    assert gappy_by_name["spectrum_statistics_valid_frac"] == pytest.approx(
        169 / 200
    )
    assert gappy_by_name["spectrum_statistics_valid_span"] == pytest.approx(
        174 / 200
    )
    assert gappy_by_name["spectrum_statistics_bin0_mean"] == 0.0
    assert gappy_by_name["spectrum_statistics_bin15_mean"] == 0.0
    assert _steps.gradient_kind(encoder) == "barrier"
    assert (
        "spectral statistics" in _steps.barrier("spec", encoder).reason.lower()
    )
    zero_opts = lazy.spectrum.Statistics(n_bins=0, n_peaks=0, n_troughs=0)
    out = zero_opts.fit_transform([spectrum])
    assert out.shape == (1, len(lazy.spectrum.STATISTICS))


def test_spectrum_statistics_scale_invariance_and_extreme_scales():
    import warnings  # noqa: PLC0415

    x = np.linspace(0.0, 1.0, 200)
    base = (
        1.0
        + 0.4 * x
        + 3.0 * np.exp(-0.5 * ((x - 0.3) / 0.015) ** 2)
        - 2.2 * np.exp(-0.5 * ((x - 0.72) / 0.015) ** 2)
    )
    encoder = lazy.spectrum.Statistics().fit([base])
    names = list(encoder.get_feature_names_out())
    amplitude_cols = {
        f"spectrum_statistics_{col}"
        for col in ("mean", "std", "median", "iqr", "dynamic_range")
    }
    log_col = names.index("spectrum_statistics_log_rms")
    amp_idx = [idx for idx, name in enumerate(names) if name in amplitude_cols]
    inv_idx = [
        idx
        for idx, name in enumerate(names)
        if name not in amplitude_cols and idx != log_col
    ]
    ref = encoder.transform([base])[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for factor in (1e-17, 1e20, 1e80, 1e150, 1e200):
            row = encoder.transform([base * factor])[0]
            assert np.isfinite(row).all()
            np.testing.assert_allclose(row[inv_idx], ref[inv_idx], rtol=1e-9)
            np.testing.assert_allclose(
                row[amp_idx], ref[amp_idx] * factor, rtol=1e-9
            )
            assert row[log_col] == pytest.approx(
                ref[log_col] + np.log10(factor), abs=1e-9
            )


def test_spectrum_statistics_edge_cases_and_fast_smoothing():
    import time  # noqa: PLC0415

    from lazy import spectrum as spec_mod  # noqa: PLC0415

    zeros = lazy.spectrum.Statistics().fit_transform([np.zeros(32)])[0]
    assert np.isfinite(zeros).all()
    names = list(
        lazy.spectrum.Statistics().fit([np.zeros(32)]).get_feature_names_out()
    )
    assert zeros[names.index("spectrum_statistics_log_rms")] == -300.0

    peaks_only = lazy.spectrum.Statistics(n_bins=0, n_peaks=2, n_troughs=0).fit(
        [np.linspace(0.0, 1.0, 64)]
    )
    assert (
        len(peaks_only.get_feature_names_out())
        == len(lazy.spectrum.STATISTICS) + 6
    )
    troughs_only = lazy.spectrum.Statistics(
        n_bins=0, n_peaks=0, n_troughs=2
    ).fit([np.linspace(0.0, 1.0, 64)])
    assert (
        len(troughs_only.get_feature_names_out())
        == len(lazy.spectrum.STATISTICS) + 6
    )
    assert peaks_only._stacked([np.ones((2, 4))]) is None

    # Uniform filter smoothing agrees with an exact reflected/edge boxcar mean.
    rng = np.random.default_rng(7)
    short = rng.normal(size=128)
    window = 5
    pad = window // 2
    exact = np.convolve(
        np.pad(short, pad, mode="edge"), np.ones(window) / window, mode="valid"
    )
    fast = spec_mod.ndimage.uniform_filter1d(short, size=window, mode="nearest")
    np.testing.assert_allclose(fast, exact, rtol=1e-12, atol=1e-12)

    long_spec = rng.normal(size=100_000)
    t0 = time.perf_counter()
    long_row = lazy.spectrum.Statistics().fit_transform([long_spec])
    assert time.perf_counter() - t0 < 0.5
    assert np.isfinite(long_row).all()


def test_multi_channel_time_statistics_and_spectrum_match_per_channel_encoding(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(19)
    arrays = [
        rng.normal(size=(16, 3)).cumsum(axis=0),
        np.column_stack(
            [
                np.ones(8),
                np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, np.inf]),
                np.arange(8.0) ** 2,
            ]
        ),
        rng.normal(size=(24, 3)),
    ]
    frames = [pd.DataFrame(arr, columns=["g", "r", "i"]) for arr in arrays]
    lists = [arr.tolist() for arr in arrays]

    for cls, kwargs in (
        (lazy.time.Statistics, {}),
        (lazy.time.PowerSpectrum, {"n_octaves": 4}),
    ):
        inferred = cls(cache=tmp_path, **kwargs).fit(arrays)
        assert inferred.n_channels_ == 3
        expected = np.hstack(
            [
                cls(**kwargs).fit_transform([arr[:, ch] for arr in arrays])
                for ch in range(3)
            ]
        )
        np.testing.assert_allclose(
            inferred.transform(arrays), expected, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            inferred.transform(frames), expected, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            inferred.transform(lists), expected, rtol=1e-12, atol=1e-12
        )
        prefix = (
            "time_statistics"
            if isinstance(inferred, lazy.time.Statistics)
            else "time_powerspectrum"
        )
        single_names = [
            name.removeprefix(f"{prefix}_")
            for name in cls(**kwargs)
            .fit([arrays[0][:, 0]])
            .get_feature_names_out()
        ]
        expected_names = []
        for ch in range(3):
            for name in single_names:
                expected_names.append(f"{prefix}_channel{ch}_{name}")
        assert list(inferred.get_feature_names_out()) == expected_names

        # Explicit n_channels=3 and inferred fit both serve warm cache hits
        # for arrays and DataFrame cells without invoking _encode.
        explicit = cls(n_channels=3, cache=tmp_path, **kwargs).fit(arrays)
        np.testing.assert_allclose(
            explicit.transform(arrays), expected, rtol=1e-12, atol=1e-12
        )
        cached = cls(n_channels=3, cache=tmp_path, **kwargs).fit(frames)
        with monkeypatch.context() as scoped:
            scoped.setattr(
                type(cached),
                "_encode",
                lambda self, items: (_ for _ in ()).throw(
                    AssertionError("cache should serve warm items")
                ),
            )
            np.testing.assert_array_equal(cached.transform(frames), expected)
            np.testing.assert_array_equal(cached.transform(arrays), expected)
            warm_inferred = cls(cache=tmp_path, **kwargs).fit(frames)
            np.testing.assert_array_equal(
                warm_inferred.transform(frames), expected
            )

        with pytest.raises(ValueError, match="n_channels"):
            cls(n_channels=2, **kwargs).fit_transform(arrays)
        with pytest.raises(ValueError, match="n_channels"):
            inferred.transform([np.arange(10.0)])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        spec_alias = lazy.time.Spectrum(n_octaves=4).fit(arrays)
    np.testing.assert_allclose(
        spec_alias.transform(arrays),
        lazy.time.PowerSpectrum(n_octaves=4).fit_transform(arrays),
    )

    all_missing = lazy.time.Statistics().fit([None, np.full((4, 3), np.nan)])
    assert all_missing.n_channels_ == 1


def test_a_failed_time_encoder_fit_does_not_set_n_channels():
    for bad in (0, -1, True, "2"):
        encoder = lazy.time.Statistics(n_channels=bad)
        with pytest.raises(ValueError, match="n_channels"):
            encoder.fit([np.ones((4, 2))])
        assert not hasattr(encoder, "n_channels_")

    fitted = lazy.time.Statistics().fit([np.ones((4, 2))])
    fitted.set_params(batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        fitted.fit([np.ones((4, 3))])
    assert not hasattr(fitted, "n_channels_")
    assert not hasattr(fitted, "_n_features_out")
    with pytest.raises(exceptions.NotFittedError):
        fitted.transform([np.ones((4, 2))])


def test_fitting_a_transposed_multi_channel_series_warns():
    transposed = [np.ones((3, 100))]
    with pytest.warns(lazy.LazyWarning, match=r"\(length, n_channels\)"):
        lazy.time.Statistics().fit(transposed)
    with pytest.warns(lazy.LazyWarning, match=r"\(length, n_channels\)"):
        lazy.time.PowerSpectrum(n_channels=100).fit(transposed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.LazyWarning)
        lazy.time.Statistics().fit([np.ones((100, 3))])
        lazy.time.Statistics().fit([np.ones(3)])


def test_short_first_item_before_longer_series_does_not_warn_of_transposition():
    short = np.ones((1, 5))
    long_series = np.ones((80, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.LazyWarning)
        for encoder in (
            lazy.time.Statistics(),
            lazy.time.Statistics(n_channels=5),
            lazy.time.PowerSpectrum(),
            lazy.time.CrossChannel(),
        ):
            sklearn_base.clone(encoder).fit([short, long_series])
            sklearn_base.clone(encoder).fit([long_series, short])
        lazy.time.Statistics().fit(
            [None, short, np.full((80, 5), np.nan), long_series]
        )
        lazy.time.Statistics().fit(
            [pd.DataFrame(short), pd.DataFrame(long_series)]
        )
        lazy.time.Statistics().fit(np.ones((2, 80, 5)))
        lazy.time.Statistics().fit([np.ones((5, 5))])
        lazy.time.Statistics().fit([None, np.full((3, 100), np.nan)])
        lazy.time.Statistics().fit(np.full((2, 3, 100), np.nan))
        lazy.time.Statistics().fit([np.ones((10, 5)), np.ones((10, 20))])
        lazy.time.Statistics().fit([np.ones((10, 20)), np.ones((10, 5))])


def test_transposed_table_warns_regardless_of_item_order():
    for table in (
        [np.ones((3, 100)), np.ones((3, 100))],
        np.ones((2, 3, 100)),
        [pd.DataFrame(np.ones((3, 100))), pd.DataFrame(np.ones((3, 100)))],
    ):
        with pytest.warns(lazy.LazyWarning, match=r"\(length, n_channels\)"):
            lazy.time.Statistics().fit(table)

    for first_pair, second_pair in (
        (
            [np.ones((1, 5)), np.ones((3, 5))],
            [np.ones((3, 5)), np.ones((1, 5))],
        ),
        (
            [np.ones((3, 50)), np.ones((3, 100))],
            [np.ones((3, 100)), np.ones((3, 50))],
        ),
        (
            [None, np.ones((3, 100)), np.full((80, 100), np.nan)],
            [np.full((80, 100), np.nan), np.ones((3, 100)), None],
        ),
    ):
        with warnings.catch_warnings(record=True) as rec_a:
            warnings.simplefilter("always")
            lazy.time.Statistics().fit(first_pair)
        with warnings.catch_warnings(record=True) as rec_b:
            warnings.simplefilter("always")
            lazy.time.Statistics().fit(second_pair)
        assert len(rec_a) == 1
        assert len(rec_b) == 1
        assert str(rec_a[0].message) == str(rec_b[0].message)
        assert "(length, n_channels)" in str(rec_a[0].message)


def test_one_dimensional_time_series_keeps_names_shapes_and_cache_identity():
    assert lazy.time.Statistics()._width() == len(lazy.time.STATISTICS)
    assert lazy.time.PowerSpectrum(n_octaves=4)._width() == 7
    with pytest.raises(ValueError, match="n_channels"):
        lazy.time.Statistics(n_channels=0)._width()

    series = [np.linspace(0.0, 2.0, 16), np.array([1.0, 3.0, 2.0, 4.0])]
    single_col = [arr[:, None] for arr in series]
    for encoder in (
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(n_octaves=4),
    ):
        fitted = sklearn_base.clone(encoder).fit(series)
        assert fitted.n_channels_ == 1
        fixed = [np.ones((6,)), np.arange(6.0)]
        assert fitted._stacked(fixed).shape == (2, 6)
        assert '"n_channels"' not in fitted._cache_identity()
        cols_first = list(fitted.get_feature_names_out())
        assert all("channel0" not in name for name in cols_first)
        np.testing.assert_array_equal(
            fitted.transform(single_col), fitted.transform(series)
        )
        restored = pickle.loads(pickle.dumps(fitted))
        saved_state = vars(restored).copy()
        saved_state.pop("n_channels", None)
        saved_state.pop("n_channels_", None)
        legacy = type(fitted).__new__(type(fitted))
        legacy.__setstate__(saved_state)
        np.testing.assert_array_equal(
            legacy.transform(series), fitted.transform(series)
        )


def test_an_unobserved_channel_sets_only_its_own_columns_to_nan_and_warns(
    tmp_path,
):
    ch0 = np.array([1.0, 2.5, 4.0, 3.0, 5.5])
    ch2 = np.array([-1.0, 0.0, 2.0, 1.0, 3.0])
    good = np.column_stack([ch0, ch2, ch0 + ch2])
    one_dead = np.column_stack([ch0, np.full(5, np.nan), ch2])
    two_dead = pd.DataFrame(
        {"a": np.full(4, np.nan), "b": np.full(4, np.nan), "c": ch2[:4]}
    )
    all_nan_df = pd.DataFrame(np.full((4, 3), np.nan))

    for encoder in (
        lazy.time.Statistics(cache=tmp_path),
        lazy.time.PowerSpectrum(n_octaves=3, cache=tmp_path),
    ):
        fitted = encoder.fit([good, all_nan_df])
        per_channel = fitted._n_features_out // 3
        with warnings.catch_warnings():
            warnings.simplefilter("error", lazy.LazyWarning)
            clean_rows = fitted.transform([good, all_nan_df])
        assert np.isfinite(clean_rows[0]).all()
        assert np.isnan(clean_rows[1]).all()

        with pytest.warns(lazy.LazyWarning, match="unobserved channel"):
            rows = fitted.transform([good, one_dead, two_dead, all_nan_df])
        np.testing.assert_array_equal(rows[0], clean_rows[0])
        assert np.isnan(rows[3]).all()

        single = sklearn_base.clone(encoder).fit([ch0])
        np.testing.assert_allclose(
            rows[1, :per_channel], single.transform([ch0])[0], rtol=1e-12
        )
        assert np.isnan(rows[1, per_channel : 2 * per_channel]).all()
        np.testing.assert_allclose(
            rows[1, 2 * per_channel :], single.transform([ch2])[0], rtol=1e-12
        )

        assert np.isnan(rows[2, : 2 * per_channel]).all()
        np.testing.assert_allclose(
            rows[2, 2 * per_channel :],
            single.transform([ch2[:4]])[0],
            rtol=1e-12,
        )


def test_multi_channel_forward_and_gradients_isolate_each_channel():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(29)
    items = list(rng.normal(size=(3, 12, 2)))
    for encoder in (
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(n_octaves=4),
    ):
        fitted = encoder.fit(items)
        stacked = fitted._stacked(items)
        assert stacked.shape == (3, 12, 2)
        tensor = torch.tensor(stacked, requires_grad=True)
        out = fitted.forward(tensor)
        expected = fitted.transform(items)
        np.testing.assert_allclose(
            out.detach().numpy(), expected, rtol=1e-12, atol=1e-12
        )
        per_ch = len(expected[0]) // 2
        out[:, :per_ch].sum().backward(retain_graph=True)
        grad_ch0 = tensor.grad.detach().clone()
        assert grad_ch0[:, :, 0].abs().sum() > 0
        assert (grad_ch0[:, :, 1] == 0).all()
        tensor.grad.zero_()
        out[:, per_ch:].sum().backward()
        assert tensor.grad[:, :, 1].abs().sum() > 0
        assert (tensor.grad[:, :, 0] == 0).all()

        with pytest.raises(_steps.BarrierError, match="2 channels"):
            fitted.forward(torch.ones((2, 12), requires_grad=True))
        bad_np = np.ones((2, 12, 2))
        bad_np[0, 1, 0] = np.nan
        with pytest.raises(_steps.BarrierError, match="all finite"):
            fitted.forward(torch.tensor(bad_np, requires_grad=True))


def test_a_tabularizer_propagates_multi_channel_time_statistics_and_gradients(
    monkeypatch,
):
    pytest.importorskip("torch")
    import fakes  # noqa: PLC0415

    from lazy import interp  # noqa: PLC0415

    cls = fakes.install("tabpfn", monkeypatch)
    rng = np.random.default_rng(41)
    curves = [rng.normal(size=(10, 2)) for _ in range(28)]
    frame = pd.DataFrame({"curve": curves, "x": rng.normal(size=28)})
    y = (
        np.array([c[:, 0].mean() - 2.0 * c[:, 1].mean() for c in curves])
        + 0.2 * frame["x"].to_numpy()
    )
    tab = lazy.Tabularizer(
        {"curve": lazy.time.PowerSpectrum(n_octaves=3)},
        statistics="all",
        n_columns=None,
    )
    pipe = lazy.make_pipeline(
        tab,
        cls(
            n_estimators=2,
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
            version="v3",
        ),
    ).fit(frame.iloc[:20], y[:20])
    assert pipe[0].statistics_["curve"].n_channels == 2
    exp = interp.explain(
        pipe,
        frame.iloc[20:],
        y[20:],
        frame.iloc[:20],
        y[:20],
        method="gradient",
    )
    assert exp.item_values["curve"].shape == (1, 8, 10, 2)
    assert np.isfinite(exp.item_values["curve"]).all()
    assert np.abs(exp.item_values["curve"]).sum() > 0


def _expected_welch_octaves(x, y, n_octaves):
    """Reference Welch octave coherence using ``scipy.signal.coherence``."""
    from scipy import signal  # noqa: PLC0415

    n = len(x)
    nperseg = max(4, n // 4)
    noverlap = nperseg // 2
    step = nperseg - noverlap
    if n < nperseg + step:
        return np.zeros(n_octaves, dtype=np.float64)
    freqs, cxy = signal.coherence(
        x,
        y,
        fs=1.0,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
    )
    freqs = freqs[1:]
    cxy = np.where(np.isfinite(cxy[1:]), cxy[1:], 0.0)
    octaves = np.minimum(
        np.floor(-np.log2(2.0 * freqs)).astype(int), n_octaves - 1
    )
    counts = np.bincount(octaves, minlength=n_octaves)
    sums = np.bincount(octaves, cxy, n_octaves)
    return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def test_cross_channel_emits_expected_names_and_per_channel_mean_and_scale(
    tmp_path,
):
    rng = np.random.default_rng(7)
    arr3 = rng.normal(size=(32, 3))
    df3 = pd.DataFrame(arr3, columns=["a", "b", "c"])
    enc = lazy.time.CrossChannel(cache=tmp_path).fit([arr3])
    assert enc.n_octaves == 4

    names = list(enc.get_feature_names_out())
    expected_names = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        prefix = f"time_crosschannel_pair{a}_{b}_"
        expected_names.extend(
            [
                f"{prefix}corr0",
                f"{prefix}xcorr_peak",
                f"{prefix}xcorr_lag",
                *[f"{prefix}coherence_octave{j}" for j in range(4)],
            ]
        )
    for ch in range(3):
        expected_names.extend(
            [
                f"time_crosschannel_channel{ch}_mean",
                f"time_crosschannel_channel{ch}_scale",
            ]
        )
    assert names == expected_names

    out_arr = enc.transform([arr3])
    out_df = enc.transform([df3])
    assert out_arr.shape == (1, 3 * 7 + 6)
    np.testing.assert_allclose(out_arr, out_df, atol=1e-12)
    np.testing.assert_allclose(out_arr[0, -6::2], arr3.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(out_arr[0, -5::2], arr3.std(axis=0), atol=1e-12)
    # Cached replay and pickle restore identically.
    np.testing.assert_array_equal(enc.transform([arr3]), out_arr)
    restored = pickle.loads(pickle.dumps(enc))
    np.testing.assert_array_equal(restored.transform([arr3]), out_arr)
    assert isinstance(
        encoders.get_encoder("time_cross_channel"), lazy.time.CrossChannel
    )
    assert encoders.capabilities("time_cross_channel").gradient_kind == (
        "differentiable"
    )


def test_cross_channel_matches_numpy_on_identical_and_negated_series():
    t = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    base = np.sin(t) + 0.5 * np.cos(3.0 * t)
    identical = np.column_stack([base, 2.5 * base + 1.0])
    negated = np.column_stack([base, -0.7 * base + 3.0])
    enc = lazy.time.CrossChannel(n_octaves=4).fit([identical])
    names = list(enc.get_feature_names_out())

    pos_row = dict(zip(names, enc.transform([identical])[0], strict=True))
    neg_row = dict(zip(names, enc.transform([negated])[0], strict=True))
    assert pos_row["time_crosschannel_pair0_1_corr0"] == pytest.approx(
        1.0, abs=1e-12
    )
    assert pos_row["time_crosschannel_pair0_1_xcorr_peak"] == pytest.approx(
        1.0, abs=1e-12
    )
    assert pos_row["time_crosschannel_pair0_1_xcorr_lag"] == 0.0
    assert neg_row["time_crosschannel_pair0_1_corr0"] == pytest.approx(
        np.corrcoef(negated[:, 0], negated[:, 1])[0, 1], abs=1e-12
    )
    assert neg_row["time_crosschannel_pair0_1_xcorr_peak"] == pytest.approx(
        -1.0, abs=1e-12
    )
    assert neg_row["time_crosschannel_pair0_1_xcorr_lag"] == 0.0
    for idx in (0, 1, 2):
        key = f"time_crosschannel_pair0_1_coherence_octave{idx}"
        assert pos_row[key] == pytest.approx(1.0, abs=1e-12)
        assert neg_row[key] == pytest.approx(1.0, abs=1e-12)
    assert pos_row["time_crosschannel_pair0_1_coherence_octave3"] == 0.0
    assert neg_row["time_crosschannel_channel1_mean"] == pytest.approx(
        negated[:, 1].mean(), abs=1e-12
    )
    assert neg_row["time_crosschannel_channel1_scale"] == pytest.approx(
        negated[:, 1].std(), abs=1e-12
    )


def test_a_channel_delayed_by_three_samples_gives_a_lag_of_three():
    from scipy import signal  # noqa: PLC0415

    pulse = np.zeros(24)
    pulse[8:13] = [0.2, 0.7, 1.0, 0.7, 0.2]
    enc = lazy.time.CrossChannel(n_octaves=4).fit(
        [np.column_stack([pulse] * 2)]
    )
    names = list(enc.get_feature_names_out())
    for shift in (3, -4):
        delayed = np.roll(pulse, shift)
        pair = np.column_stack([pulse, delayed])
        row = dict(zip(names, enc.transform([pair])[0], strict=True))
        xc = pulse - pulse.mean()
        yc = delayed - delayed.mean()
        denom = np.sqrt((xc @ xc) * (yc @ yc))
        full = signal.correlate(yc, xc, mode="full") / denom
        lags = signal.correlation_lags(len(pulse), len(pulse), mode="full")
        order = np.argsort(np.abs(lags) + (lags < 0) * 0.25)
        best = order[np.argmax(np.abs(full[order]))]
        assert row["time_crosschannel_pair0_1_xcorr_lag"] == float(shift)
        assert row["time_crosschannel_pair0_1_xcorr_lag"] == float(lags[best])
        assert row["time_crosschannel_pair0_1_xcorr_peak"] == pytest.approx(
            full[best], abs=1e-10
        )


@pytest.mark.parametrize("length", [4, 5, 16, 48, 64, 256, 2048])
def test_cross_channel_coherence_matches_scipy_welch_across_octaves(length):
    rng = np.random.default_rng(11 + length)
    arr = rng.normal(size=(length, 3))
    enc = lazy.time.CrossChannel(n_octaves=4).fit([arr])
    out = enc.transform([arr])[0]
    for pair_idx, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        expected = _expected_welch_octaves(arr[:, a], arr[:, b], 4)
        start = pair_idx * 7 + 3
        np.testing.assert_allclose(out[start : start + 4], expected, atol=1e-12)


def test_cross_channel_coherence_separates_coupled_octave_from_noise():
    rng = np.random.default_rng(17)
    enc = lazy.time.CrossChannel(n_octaves=8).fit([rng.normal(size=(256, 2))])
    for length in (16, 64, 256):
        pairs = [rng.normal(size=(length, 2)) for _ in range(200)]
        coh = enc.transform(pairs)[:, 3:11]
        assert float(coh.mean(axis=0).max()) < 0.3

    x = rng.normal(size=256)
    fx = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(256)
    mask_oct2 = (freqs > 2**-4) & (freqs <= 2**-3)
    x_oct2 = np.fft.irfft(np.where(mask_oct2, fx, 0.0), n=256)
    fn = np.fft.rfft(rng.normal(size=256))
    noise_other = np.fft.irfft(np.where(~mask_oct2, fn, 0.0), n=256)
    y = x_oct2 + noise_other
    coh_coupled = enc.transform([np.column_stack([x, y])])[0, 3:11]
    assert coh_coupled[2] > 0.6
    others = np.delete(coh_coupled, 2)
    assert float(others.max()) < 0.35


def test_cross_channel_noise_null_coherence_matches_from_256_to_4096():
    rng = np.random.default_rng(19)
    enc = lazy.time.CrossChannel(n_octaves=4).fit([rng.normal(size=(256, 2))])
    n_draws = 120
    pairs_256 = [rng.normal(size=(256, 2)) for _ in range(n_draws)]
    pairs_4096 = [rng.normal(size=(4096, 2)) for _ in range(n_draws)]
    coh_256 = enc.transform(pairs_256)[:, 3:7]
    coh_4096 = enc.transform(pairs_4096)[:, 3:7]
    mean_256 = coh_256.mean(axis=0)
    mean_4096 = coh_4096.mean(axis=0)
    se = np.sqrt(
        coh_256.var(axis=0, ddof=1) / n_draws
        + coh_4096.var(axis=0, ddof=1) / n_draws
    )
    assert np.all((mean_256 > 0.10) & (mean_256 < 0.22))
    assert np.all((mean_4096 > 0.10) & (mean_4096 < 0.22))
    assert np.all(np.abs(mean_256 - mean_4096) < 4.0 * se)


def test_cross_channel_is_invariant_to_extreme_channel_scales():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(23)
    base = rng.normal(size=(48, 3))
    enc = lazy.time.CrossChannel(n_octaves=4).fit([base])
    ref = enc.transform([base])[0]
    for factor in (1e-90, 1e80):
        scaled = base * factor
        got = enc.transform([scaled])[0]
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got[:-6], ref[:-6], atol=1e-12)
        np.testing.assert_allclose(
            got[-6:] / factor, ref[-6:], rtol=1e-12, atol=1e-12
        )
        tensor = torch.tensor(
            scaled[None, :, :], dtype=torch.float64, requires_grad=True
        )
        out = enc.forward(tensor)
        assert bool(torch.isfinite(out).all())
        np.testing.assert_allclose(
            out.detach().numpy()[0], got, rtol=1e-10, atol=1e-10
        )
        # Check gradients on smooth pairwise columns + stats.
        smooth = [i for i in range(out.shape[1]) if i not in (2, 9, 16)]
        out[:, smooth].sum().backward()
        assert bool(torch.isfinite(tensor.grad).all())


def test_a_channel_with_no_finite_value_sets_only_its_pairs_and_stats_to_nan():
    rng = np.random.default_rng(29)
    full = rng.normal(size=(40, 3))
    partial = full.copy()
    partial[:, 2] = np.nan
    gapped = full.copy()
    gapped[5, 0] = np.nan
    enc = lazy.time.CrossChannel(n_octaves=4).fit([full])
    with pytest.warns(lazy.LazyWarning, match="no finite value"):
        out = enc.transform([full, partial, None, gapped])
    assert np.isfinite(out[0]).all()
    # Partial item: pair (0, 1) and channels 0, 1 mean/scale stay finite.
    assert np.isfinite(out[1, :7]).all()
    assert np.isnan(out[1, 7:21]).all()
    assert np.isfinite(out[1, 21:25]).all()
    assert np.isnan(out[1, 25:27]).all()
    # Fully missing item is all NaN.
    assert np.isnan(out[2]).all()
    # Single gap in channel 0 matches compressed jointly-finite pair (0, 1).
    keep = np.isfinite(gapped[:, 0]) & np.isfinite(gapped[:, 1])
    compressed = np.column_stack([gapped[keep, 0], gapped[keep, 1]])
    pair_enc = lazy.time.CrossChannel(n_octaves=4).fit([compressed])
    np.testing.assert_allclose(
        out[3, :7], pair_enc.transform([compressed])[0, :7], atol=1e-12
    )


def test_fitting_cross_channel_on_one_channel_warns_and_returns_stats():
    torch = pytest.importorskip("torch")

    series = np.arange(10.0)
    with pytest.warns(lazy.LazyWarning, match="n_channels=1"):
        enc = lazy.time.CrossChannel(n_octaves=3).fit([series])
    assert list(enc.get_feature_names_out()) == [
        "time_crosschannel_mean",
        "time_crosschannel_scale",
    ]
    out = enc.transform([series])
    assert out.shape == (1, 2)
    np.testing.assert_allclose(
        out[0], [series.mean(), series.std()], atol=1e-12
    )
    fwd = enc.forward(torch.tensor(series[None, :], dtype=torch.float64))
    assert fwd.shape == (1, 2)
    np.testing.assert_allclose(fwd.detach().numpy(), out, atol=1e-12)
    with pytest.raises(ValueError, match="n_octaves must be a positive"):
        lazy.time.CrossChannel(n_octaves=0).fit([np.ones((8, 2))])


def test_cross_channel_constant_and_single_sample_series_give_zero_dependence():
    torch = pytest.importorskip("torch")

    enc = lazy.time.CrossChannel(n_octaves=3).fit([np.ones((16, 3))])
    const_np = np.full((1, 16, 3), 5.0, dtype=np.float64)
    const_np[0, :, 1] = np.linspace(0.0, 1.0, 16)
    got = enc.transform(list(const_np))
    assert np.all(got[0, :18] == 0.0)
    assert got[0, 18] == pytest.approx(5.0, abs=1e-12)
    assert got[0, 19] == 0.0

    # Pairwise and constant-channel scale grads are 0; constant mean is 1/n.
    const_t = torch.tensor(const_np, dtype=torch.float64, requires_grad=True)
    const_out = enc.forward(const_t)
    assert bool(torch.isfinite(const_out).all())
    const_out[0, [*range(18), 19]].sum().backward(retain_graph=True)
    assert bool(torch.isfinite(const_t.grad).all())
    assert float(const_t.grad[:, :, 0].abs().sum()) == 0.0
    const_t.grad.zero_()
    const_out[0, 18].backward()
    np.testing.assert_allclose(
        const_t.grad.detach().numpy()[0, :, 0], 1.0 / 16.0, atol=1e-12
    )

    single = np.array([[[2.0, 4.0, 6.0]]], dtype=np.float64)
    single_out = enc.transform(list(single))
    assert np.all(single_out[0, :18] == 0.0)
    np.testing.assert_allclose(
        single_out[0, 18:], [2.0, 0.0, 4.0, 0.0, 6.0, 0.0]
    )
    single_t = torch.tensor(single, dtype=torch.float64, requires_grad=True)
    single_fwd = enc.forward(single_t)
    assert bool(torch.isfinite(single_fwd).all())
    np.testing.assert_allclose(
        single_fwd.detach().numpy(), single_out, atol=1e-12
    )
    single_fwd.sum().backward()
    assert bool(torch.isfinite(single_t.grad).all())
    np.testing.assert_allclose(single_t.grad.detach().numpy(), 1.0, atol=1e-12)


def test_cross_channel_forward_matches_transform_and_passes_gradcheck():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(13)
    enc = lazy.time.CrossChannel(n_octaves=3).fit([rng.normal(size=(16, 3))])
    for length in (2, 6, 8, 16, 32):
        batch = np.stack(
            [rng.normal(size=(length, 3)) for _ in range(2)], axis=0
        ).astype(np.float64)
        expected = enc.transform(list(batch))
        tensor = torch.tensor(batch, dtype=torch.float64, requires_grad=True)
        got = enc.forward(tensor)
        np.testing.assert_allclose(got.detach().numpy(), expected, atol=1e-10)

    # float32 input preserves float32 output dtype.
    arr32 = rng.normal(size=(2, 16, 3)).astype(np.float32)
    out32 = enc.forward(torch.tensor(arr32, dtype=torch.float32))
    assert out32.dtype == torch.float32

    # xcorr_lag indices have zero gradient; smooth columns pass gradcheck.
    batch16 = rng.normal(size=(1, 16, 3)).astype(np.float64)
    sample = torch.tensor(batch16, dtype=torch.float64, requires_grad=True)
    out16 = enc.forward(sample)
    lag_cols = [2, 8, 14]
    out16[:, lag_cols].sum().backward(retain_graph=True)
    assert float(sample.grad.abs().sum()) == 0.0
    sample.grad.zero_()

    smooth_cols = [idx for idx in range(out16.shape[1]) if idx not in lag_cols]
    torch.autograd.gradcheck(
        lambda x: enc.forward(x)[:, smooth_cols],
        (sample,),
        atol=1e-6,
        rtol=1e-4,
    )


def test_cross_channel_supports_tabularizer_gradient_explanations(monkeypatch):
    pytest.importorskip("torch")
    import fakes  # noqa: PLC0415

    from lazy import interp  # noqa: PLC0415

    rng = np.random.default_rng(31)
    cls = fakes.install("tabpfn", monkeypatch)
    curves = [rng.normal(size=(12, 3)) for _ in range(28)]
    frame = pd.DataFrame({"curve": curves, "x": rng.normal(size=28)})
    y = (
        np.array(
            [
                np.corrcoef(c[:, 0], c[:, 1])[0, 1] + 0.2 * c[:, 2].mean()
                for c in curves
            ]
        )
        + 0.1 * frame["x"].to_numpy()
    )
    pipe = lazy.make_pipeline(
        lazy.Tabularizer(
            {"curve": lazy.time.CrossChannel(n_octaves=3)},
            statistics=False,
            n_columns=None,
        ),
        cls(
            n_estimators=2,
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
            version="v3",
        ),
    ).fit(frame.iloc[:20], y[:20])
    exp = interp.explain(
        pipe,
        frame.iloc[20:],
        y[20:],
        frame.iloc[:20],
        y[:20],
        method="gradient",
    )
    assert exp.item_values["curve"].shape == (1, 8, 12, 3)
    assert np.isfinite(exp.item_values["curve"]).all()
    assert float(np.abs(exp.item_values["curve"]).sum()) > 0


@pytest.mark.parametrize(
    "kind", ["statistics", "power_spectrum", "spectrum", "cross_channel"]
)
def test_a_failed_refit_leaves_a_classical_time_encoder_unfitted(kind):
    def _make():
        if kind == "statistics":
            return lazy.time.Statistics()
        if kind == "power_spectrum":
            return lazy.time.PowerSpectrum(n_octaves=3)
        if kind == "spectrum":
            with pytest.warns(FutureWarning, match="PowerSpectrum"):
                return lazy.time.Spectrum(n_octaves=3)
        return lazy.time.CrossChannel(n_octaves=3)

    reg = np.ones((8, 2))
    irr = pd.DataFrame(
        {
            "time": [0.0, 1.0, 0.5, 1.5],
            "channel": ["g", "g", "r", "r"],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    two_col_table = pd.DataFrame({"a": [reg], "b": [reg]})
    cases = (
        ("n_channels", {"n_channels": 0}, [reg]),
        ("batch_size", {"batch_size": 0}, [reg]),
        ("irregular", {}, irr),
        ("shape", {}, two_col_table),
    )
    for label, params, bad_X in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.LazyWarning)
            enc = _make().fit([reg])
        if params:
            enc.set_params(**params)
        with pytest.raises(ValueError), warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.LazyWarning)
            enc.fit(bad_X)
        assert not hasattr(enc, "n_channels_"), label
        assert not hasattr(enc, "_n_features_out"), label
        with pytest.raises(exceptions.NotFittedError):
            enc.transform([reg])


def test_classical_time_encoders_keep_wide_frames_and_array_returns_none():
    wide = pd.DataFrame({"g": [1.0, 2.0, 3.0, 4.0], "r": [2.0, 4.0, 6.0, 8.0]})
    irr = pd.DataFrame(
        {
            "time": [0.0, 1.0],
            "channel": ["g", "g"],
            "value": [1.0, 2.0],
        }
    )
    arr = wide.to_numpy(dtype=np.float64)
    for enc in (
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(n_octaves=3),
        lazy.time.CrossChannel(n_octaves=3),
    ):
        np.testing.assert_array_equal(
            enc.fit_transform([wide]),
            enc.transform([arr]),
        )
        assert enc._array(irr) is None
        np.testing.assert_array_equal(enc._array(wide), arr)
