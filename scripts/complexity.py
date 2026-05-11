# %%
import torch
import torch.distributions as dist
import time
import numpy as np
from collections import defaultdict
from tqdm.auto import tqdm, trange
import gc
import pickle
import matplotlib.pyplot as plt
from pathlib import Path


def create_low_rank_plus_diag_distribution(mean, cov_factor, cov_diag):
    return dist.LowRankMultivariateNormal(mean, cov_factor, cov_diag)


def create_full_rank_distribution(mean, covariance):
    return dist.MultivariateNormal(mean, covariance)


def create_full_rank_distribution_tril(mean, covariance_tril):
    return dist.MultivariateNormal(mean, scale_tril=covariance_tril)


def create_diagonal_distribution(mean, cov_diag):
    return dist.Independent(dist.Normal(mean, cov_diag), 1)


def log_likelihood(distribution, data):
    return distribution.log_prob(data)


# %%


# Set the parameters for the distribution
batch_size = 1

# Specify the device (use 'cuda' if you have a GPU available, otherwise 'cpu')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Different ranks for the low-rank approximation
ranks = [8, 64, 512, 4096]
repetitions = 101

# Different dimensions to iterate over
dims = 2 ** np.arange(8, 20)

# Different bit precisions to test
precisions = [torch.float32, torch.float64]

# Dictionaries to store the computation times
creation_times = defaultdict(list)
log_likelihood_times = defaultdict(list)
memory_alloc = defaultdict(list)
memory_reserved = defaultdict(list)

# Results directory
results_dir = Path("results/complexity")
results_dir.mkdir(parents=True, exist_ok=True)
# %%
try:
    with open(results_dir / "creation_times.pkl", "rb") as f:
        creation_times.update(pickle.load(f))

    with open(results_dir / "log_likelihood_times.pkl", "rb") as f:
        log_likelihood_times.update(pickle.load(f))

    with open(results_dir / "memory_alloc.pkl", "rb") as f:
        memory_alloc.update(pickle.load(f))

    with open(results_dir / "memory_reserved.pkl", "rb") as f:
        memory_reserved.update(pickle.load(f))

except:
    pass

{k: len(v) for k, v in creation_times.items()}
# %%


def filter_dict(d):
    return defaultdict(list, {k: v for k, v in d.items() if len(v) == repetitions})


creation_times = filter_dict(creation_times)
log_likelihood_times = filter_dict(log_likelihood_times)
memory_alloc = filter_dict(memory_alloc)
memory_reserved = filter_dict(memory_reserved)
# %%

for dim in 2 ** np.arange(17, 20):
    for precision in precisions:
        creation_times[((dim, "tril", precision))] = []
        creation_times[((dim, "full", precision))] = []


# %%
print(
    {
        key: (value.size(), value.device)
        for key, value in locals().items()
        if isinstance(value, torch.Tensor)
    }
)


tqdm.write("--Running low rank + diag")
for dim in (tdim := tqdm(dims)):
    for precision in precisions:
        tqdm.write(f"Running dimension: {dim} with precision: {precision}")
        # Move data and parameters to the specified device
        mean_raw = torch.zeros(batch_size, dim, dtype=precision)
        data_raw = torch.randn(batch_size, dim, dtype=precision)
        cov_diag_raw = torch.abs(torch.randn(batch_size, dim, dtype=precision))

        for rank in tqdm(ranks):
            if (dim, rank, precision) in creation_times:
                data = None
                cov_factor_raw = None
                continue

            tqdm.write(f"Running rank: {rank}")
            # Create low-rank covariance matrix and move to device
            cov_factor_raw = torch.randn(batch_size, dim, rank, dtype=precision)
            data = data_raw.to(device, copy=True)
            gc.collect()
            torch.cuda.empty_cache()

            for repetition in trange(repetitions):
                initial_memory_alloc = torch.cuda.memory_allocated()
                initial_memory_reserved = torch.cuda.memory_reserved()
                mean = mean_raw.to(device, copy=True)
                cov_diag = cov_diag_raw.to(device, copy=True)
                cov_factor = cov_factor_raw.to(device, copy=True)

                # Measure the time for distribution object creation
                start_creation_time = time.time()
                distribution = create_low_rank_plus_diag_distribution(
                    mean, cov_factor, cov_diag
                )
                end_creation_time = time.time()

                # Measure the time for log likelihood calculation
                start_log_likelihood_time = time.time()
                ll = log_likelihood(distribution, data)
                end_log_likelihood_time = time.time()

                # Record the times taken
                creation_times[(dim, rank, precision)].append(
                    end_creation_time - start_creation_time
                )
                log_likelihood_times[(dim, rank, precision)].append(
                    end_log_likelihood_time - start_log_likelihood_time
                )
                memory_alloc[(dim, rank, precision)].append(
                    torch.cuda.memory_allocated() - initial_memory_alloc
                )
                memory_reserved[(dim, rank, precision)].append(
                    torch.cuda.memory_reserved() - initial_memory_reserved
                )

                del distribution
                del ll
                del mean
                del cov_diag
                del cov_factor
                gc.collect()
                torch.cuda.empty_cache()

            with open(results_dir / "creation_times.pkl", "wb") as f:
                pickle.dump(creation_times, f)

            with open(results_dir / "log_likelihood_times.pkl", "wb") as f:
                pickle.dump(log_likelihood_times, f)

            with open(results_dir / "memory_alloc.pkl", "wb") as f:
                pickle.dump(memory_alloc, f)

            with open(results_dir / "memory_reserved.pkl", "wb") as f:
                pickle.dump(memory_reserved, f)

        del mean_raw
        del data_raw
        del cov_diag_raw
        del cov_factor_raw
        del data

# %%
print(
    {
        key: (value.size(), value.device)
        for key, value in locals().items()
        if isinstance(value, torch.Tensor)
    }
)
tqdm.write("--Running tril")
for dim in (tdim := tqdm(dims)):
    for precision in precisions:
        if (dim, "tril", precision) in creation_times:
            data = None
            data_raw = None
            mean_raw = None
            cov_diag_raw = None
            cov_tril_raw = None
            continue

        tqdm.write(f"Running dimension: {dim} with precision: {precision}")
        # Move data and parameters to the specified device
        mean_raw = torch.zeros(batch_size, dim, dtype=precision)
        data_raw = torch.randn(batch_size, dim, dtype=precision)
        cov_diag_raw = torch.abs(torch.randn(batch_size, dim, dtype=precision))
        cov_tril_raw = torch.tril(
            torch.randn(batch_size, dim, dim, dtype=precision), diagonal=-1
        ) + torch.diag_embed(cov_diag_raw + 100)

        data = data_raw.to(device, copy=True)
        gc.collect()
        torch.cuda.empty_cache()

        for repetition in trange(repetitions):
            try:
                initial_memory_alloc = torch.cuda.memory_allocated()
                initial_memory_reserved = torch.cuda.memory_reserved()
                mean = mean_raw.to(device, copy=True)
                cov_tril = cov_tril_raw.to(device, copy=True)
                start_creation_time = time.time()
                distribution = create_full_rank_distribution_tril(mean, cov_tril)
                end_creation_time = time.time()

                # Measure the time for log likelihood calculation
                start_log_likelihood_time = time.time()
                ll = log_likelihood(distribution, data)
                end_log_likelihood_time = time.time()

                # Record the times taken
                creation_times[(dim, "tril", precision)].append(
                    end_creation_time - start_creation_time
                )
                log_likelihood_times[(dim, "tril", precision)].append(
                    end_log_likelihood_time - start_log_likelihood_time
                )
                memory_alloc[(dim, "tril", precision)].append(
                    torch.cuda.memory_allocated() - initial_memory_alloc
                )
                memory_reserved[(dim, "tril", precision)].append(
                    torch.cuda.memory_reserved() - initial_memory_reserved
                )

            except Exception as e:
                tqdm.write(f"Error for {(dim, 'tril', precision)}: {e}")
                break
            finally:
                try:
                    del mean
                    del cov_tril
                    del distribution
                    del ll
                except NameError as e:
                    tqdm.write(f"Error for {(dim, 'tril', precision)}: {e}")
                gc.collect()
                torch.cuda.empty_cache()

            with open(results_dir / "creation_times.pkl", "wb") as f:
                pickle.dump(creation_times, f)

            with open(results_dir / "log_likelihood_times.pkl", "wb") as f:
                pickle.dump(log_likelihood_times, f)

            with open(results_dir / "memory_alloc.pkl", "wb") as f:
                pickle.dump(memory_alloc, f)

            with open(results_dir / "memory_reserved.pkl", "wb") as f:
                pickle.dump(memory_reserved, f)

        del mean_raw
        del data_raw
        del cov_diag_raw
        del cov_tril_raw
        del data

# %%
print(
    {
        key: (value.size(), value.device)
        for key, value in locals().items()
        if isinstance(value, torch.Tensor)
    }
)
tqdm.write(f"Running full rank")
for dim in (tdim := tqdm(dims)):
    for precision in precisions:
        if (dim, "full", precision) in creation_times:
            data = None
            mean_raw = None
            cov_diag_raw = None
            cov_tril_raw = None
            cov_full_raw = None
            continue

        tqdm.write(f"Running dimension: {dim} with precision: {precision}")
        # Move data and parameters to the specified device
        mean_raw = torch.zeros(batch_size, dim, dtype=precision)
        data_raw = torch.randn(batch_size, dim, dtype=precision)

        cov_diag_raw = torch.abs(torch.randn(batch_size, dim, dtype=precision)) + 1e-4

        cov_tril_raw = torch.tril(
            torch.randn(batch_size, dim, dim, dtype=precision), diagonal=-1
        ) + torch.diag_embed(cov_diag_raw + 100)
        cov_full_raw = torch.matmul(cov_tril_raw, cov_tril_raw.transpose(-1, -2))

        data = data_raw.to(device, copy=True)
        gc.collect()
        torch.cuda.empty_cache()

        for repetition in trange(repetitions):
            try:
                initial_memory_alloc = torch.cuda.memory_allocated()
                initial_memory_reserved = torch.cuda.memory_reserved()
                mean = mean_raw.to(device, copy=True)
                cov_full = cov_full_raw.to(device, copy=True)
                # Measure the time for distribution object creation
                start_creation_time = time.time()
                distribution = create_full_rank_distribution(mean, cov_full)
                end_creation_time = time.time()

                # Measure the time for log likelihood calculation
                start_log_likelihood_time = time.time()
                ll = log_likelihood(distribution, data)
                end_log_likelihood_time = time.time()

                # Record the times taken
                creation_times[(dim, "full", precision)].append(
                    end_creation_time - start_creation_time
                )
                log_likelihood_times[(dim, "full", precision)].append(
                    end_log_likelihood_time - start_log_likelihood_time
                )
                memory_alloc[(dim, "full", precision)].append(
                    torch.cuda.memory_allocated() - initial_memory_alloc
                )
                memory_reserved[(dim, "full", precision)].append(
                    torch.cuda.memory_reserved() - initial_memory_reserved
                )

            except Exception as e:
                tqdm.write(f"Error for {(dim, 'full', precision)}: {e}")
                break
            finally:
                try:
                    del mean
                    del cov_full
                    del distribution
                    del ll
                except NameError as e:
                    tqdm.write(f"Error for {(dim, 'full', precision)}: {e}")
                gc.collect()
                torch.cuda.empty_cache()

            with open(results_dir / "creation_times.pkl", "wb") as f:
                pickle.dump(creation_times, f)

            with open(results_dir / "log_likelihood_times.pkl", "wb") as f:
                pickle.dump(log_likelihood_times, f)

            with open(results_dir / "memory_alloc.pkl", "wb") as f:
                pickle.dump(memory_alloc, f)

            with open(results_dir / "memory_reserved.pkl", "wb") as f:
                pickle.dump(memory_reserved, f)

        del mean_raw
        del data_raw
        del cov_diag_raw
        del cov_tril_raw
        del cov_full_raw
        del data

# %%
print(
    {
        key: (value.size(), value.device)
        for key, value in locals().items()
        if isinstance(value, torch.Tensor)
    }
)
tqdm.write(f"Running diag")
for dim in (tdim := tqdm(dims)):
    for precision in precisions:
        if (dim, "diag", precision) in creation_times:
            continue

        tqdm.write(f"Running dimension: {dim} with precision: {precision}")

        mean_raw = torch.zeros(batch_size, dim, dtype=precision)
        cov_diag_raw = torch.abs(torch.randn(batch_size, dim, dtype=precision)) + 1e-4
        data_raw = torch.randn(batch_size, dim, dtype=precision)
        data = data_raw.to(device, copy=True)

        gc.collect()
        torch.cuda.empty_cache()

        for repetition in trange(repetitions):
            torch.cuda.reset_peak_memory_stats(device=None)
            initial_memory_alloc = torch.cuda.memory_allocated()
            initial_memory_reserved = torch.cuda.memory_reserved()
            # Move data and parameters to the specified device

            mean = mean_raw.to(device, copy=True)
            cov_diag = cov_diag_raw.to(device, copy=True)

            start_creation_time = time.time()
            distribution = create_diagonal_distribution(mean, cov_diag)
            end_creation_time = time.time()

            # Measure the time for log likelihood calculation
            start_log_likelihood_time = time.time()
            ll = log_likelihood(distribution, data)
            end_log_likelihood_time = time.time()

            # Record the times taken
            creation_times[(dim, "diag", precision)].append(
                end_creation_time - start_creation_time
            )
            log_likelihood_times[(dim, "diag", precision)].append(
                end_log_likelihood_time - start_log_likelihood_time
            )

            memory_alloc[(dim, "diag", precision)].append(
                torch.cuda.memory_allocated() - initial_memory_alloc
            )
            memory_reserved[(dim, "diag", precision)].append(
                torch.cuda.memory_reserved() - initial_memory_reserved
            )

            del mean
            del cov_diag
            del distribution
            del ll
            gc.collect()
            torch.cuda.empty_cache()

        with open(results_dir / "creation_times.pkl", "wb") as f:
            pickle.dump(creation_times, f)

        with open(results_dir / "log_likelihood_times.pkl", "wb") as f:
            pickle.dump(log_likelihood_times, f)

        with open(results_dir / "memory_alloc.pkl", "wb") as f:
            pickle.dump(memory_alloc, f)

        with open(results_dir / "memory_reserved.pkl", "wb") as f:
            pickle.dump(memory_reserved, f)

        del mean_raw
        del data_raw
        del cov_diag_raw
        del data

# %%
# Print the results
for key in creation_times:
    dim, rank = key
    print(f"Dimension: {dim}, Rank: {rank}")
    print(f"Avg Creation Time: {np.mean(creation_times[key])}")
    print(f"Avg Log Likelihood Time: {np.mean(log_likelihood_times[key])}")
    print()


# %%

# Save the results
with open(results_dir / "creation_times_precision.pkl", "wb") as f:
    pickle.dump(creation_times, f)

with open(results_dir / "log_likelihood_times_precision.pkl", "wb") as f:
    pickle.dump(log_likelihood_times, f)

with open(results_dir / "memory_alloc_precision.pkl", "wb") as f:
    pickle.dump(memory_alloc, f)

with open(results_dir / "memory_reserved_precision.pkl", "wb") as f:
    pickle.dump(memory_reserved, f)

# %%

# Load the results
try:
    with open(results_dir / "creation_times_precision.pkl", "rb") as f:
        creation_times = pickle.load(f)

    with open(results_dir / "log_likelihood_times_precision.pkl", "rb") as f:
        log_likelihood_times = pickle.load(f)

    with open(results_dir / "memory_alloc_precision.pkl", "rb") as f:
        memory_alloc = pickle.load(f)

    with open(results_dir / "memory_reserved_precision.pkl", "rb") as f:
        memory_reserved = pickle.load(f)
except FileNotFoundError:
    pass

# %%
joint_times = {
    key: [sum(values) for values in zip(creation_times[key], log_likelihood_times[key])]
    for key in creation_times.keys()
}

creation_times_means = {
    key: np.mean(values[-100:]) for key, values in creation_times.items() if values
}

log_likelihood_times_means = {
    key: np.mean(values[-100:])
    for key, values in log_likelihood_times.items()
    if values
}

joint_times_means = {
    key: np.mean(values[-100:]) for key, values in joint_times.items() if values
}

memory_alloc_means = {
    key: np.mean(values[-100:]) for key, values in memory_alloc.items() if values
}

joint_times_sorted = defaultdict(lambda: defaultdict(dict))
for (dim, type_key, precision), value in joint_times_means.items():
    joint_times_sorted[precision][type_key][dim] = value

memory_alloc_sorted = defaultdict(lambda: defaultdict(dict))
for (dim, type_key, precision), value in memory_alloc_means.items():
    memory_alloc_sorted[precision][type_key][dim] = value

joint_times_tuples = {
    precision: {key: sorted(value.items()) for key, value in type_dict.items()}
    for precision, type_dict in joint_times_sorted.items()
}

memory_alloc_tuples = {
    precision: {key: sorted(value.items()) for key, value in type_dict.items()}
    for precision, type_dict in memory_alloc_sorted.items()
}

# %%
print("Creation Times")
for precision in precisions:
    print(f"\nPrecision: {precision}")
    for key, values in joint_times_tuples[precision].items():
        print(key)
        print(" ".join(str(v) for v in values))

# %%
print("Memory Alloc")
for precision in precisions:
    print(f"\nPrecision: {precision}")
    for key, values in memory_alloc_tuples[precision].items():
        print(key)
        print(" ".join(str((x, int(y))) for x, y in values))

# %%
import matplotlib.pyplot as plt

plt.style.use("ggplot")
key_order = [8, 64, 512, 4096]  # , "diag", "tril", "full"


def plot_lines(the_dict, precision):
    transposed_dict = defaultdict(list)
    for (dim, rank_type, p), value in the_dict.items():
        if value and p == precision:
            transposed_dict[rank_type].append((dim, np.mean(value[-100:])))

    assert set(transposed_dict.keys()) == set(
        key_order
    ), f"{set(transposed_dict.keys())} != {set(key_order)}"

    transposed_dict = {key: transposed_dict[key] for key in key_order}

    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_xscale("log")

    for key, values in transposed_dict.items():
        ax.plot(*zip(*sorted(values)), marker="o", label=key)
    ax.legend()
    ax.set_title(f"Precision: {precision}")
    return transposed_dict


# %%
for precision in precisions:
    plot_lines(creation_times, precision)
    plt.title("Creation Times")
    plt.show()

# %%
for precision in precisions:
    plot_lines(log_likelihood_times, precision)
    plt.title("Log Likelihood Times")
    plt.show()

# %%
for precision in precisions:
    plot_lines(joint_times, precision)
    plt.title("Joint Times")
    plt.show()

# %%
for precision in precisions:
    plot_lines(memory_alloc, precision)
    plt.title("Memory Allocation")
    plt.show()

# %%
for precision in precisions:
    plot_lines(memory_reserved, precision)
    plt.title("Memory Reserved")
    plt.show()


# %%
