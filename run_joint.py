#!python

print("running run_joint.py")

import os
import shutil
import zipfile
from pathlib import Path
import argparse
import socket
import numpy as np
import datetime
import hashlib

import torch
import torch.distributed as distrib
import torch.multiprocessing as mp
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
from source.utils import is_slurm_job

import source
import source.trainer

from source.distribution_training import set_min_std, postprocessing_dict


def get_names(
    input_args,
    debug=False,
    deterministic=False,
    uncertainty_extra="",
    distribution_extra="",
    extra_name="",
    extra_model_name="",
    results_path="~/logs/corr-joint-ae/results",
    kl_factor=1,
    uncertainty_scale=None,
    min_diag_std=None,
):
    results_path = Path(results_path).expanduser()
    # print(args)
    uncertainty = uncertainty_extra + (
        "vi"
        if input_args["vi"]
        else "fo" if input_args["fo"] else "mcd" if input_args["mcd"] else "det"
    )

    dataset_name = input_args["dataset"]
    dataset_name = dataset_name.split("_")[0]
    task_name = (
        f"{'debug_' if debug else ''}"
        f"{extra_name}{'_'if extra_name else ''}"
        f"{dataset_name}"
        f"{input_args['distortion_type']}"
    )
    uncertainty_name = (
        f"{extra_model_name}{'_'if extra_model_name else ''}"
        f"{distribution_extra}{input_args['distribution']}{input_args['n_dirs']}_"
        f"{'gs' if input_args['gram_schmidt'] else 'nogs'}_{uncertainty}_{input_args['random_seed']}"
        f"{'d' if deterministic else ''}"
    )
    output_folder = results_path / task_name / uncertainty_name

    # if input_args["vi"] or input_args["fo"]:
    #     kl_name = f"klfactor{kl_factor}_priorfactor{input_args['prior_factor']}_posteriorinitfactor{input_args['posterior_init_factor']}"
    #     output_folder = output_folder / kl_name

    # if uncertainty_scale is not None:
    #     output_folder = output_folder / f"uncertaintyscale{uncertainty_scale}".replace(".","_")

    # if min_diag_std is not None:
    #     output_folder = output_folder / f"mindiagstd{min_diag_std}"

    return task_name, uncertainty_name, output_folder


def main(cfg, rank=0, world_size=None):
    if rank == 0:
        print("Running ...")
        print(f"Hostname: {socket.gethostname()}-{cfg.device}")
        print(f"Process ID: {os.getgid()}")
        print(f"Slurm Job ID: {cfg.slurm_job_id}")
        print(f"Visible GPUs: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')}")
        print(f"Torch version: {torch.__version__}")
        print(f"Torch CUDA version: {torch.version.cuda}")
        print(f"Torch CUDA device count: {torch.cuda.device_count()}")
        print(f"Torch CUDA device name: {torch.cuda.get_device_name(0)}")
        print(f"Hydra config:")
        print("-" * 100)
        print(OmegaConf.to_yaml(cfg))
        print("-" * 100)

    print("starting script at", datetime.datetime.now())

    device = cfg.device.split(",")[rank]
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    data_folder = Path(cfg.dataset_path).expanduser()
    dataset_sync_path = (
        None
        if cfg.dataset_sync_path is None
        else Path(cfg.dataset_sync_path).expanduser()
    )
    load_path = None
    eval_info = None

    slurm_job_id = cfg.slurm_job_id
    distortion_type = cfg.data.distortion
    distribution = cfg.uncertainty.distribution
    vi = cfg.bayesian.vi
    fo = cfg.bayesian.fo
    ensemble = cfg.bayesian.ensemble
    assert not (vi and fo)
    mcd = cfg.bayesian.mcd
    n_dirs = cfg.uncertainty.directions
    random_seed = cfg.training.seed[0]
    deterministic = cfg.training.deterministic
    split_model = cfg.model.split_model
    split_head = cfg.model.split_head
    load_split_model = cfg.model.load_split_model
    update_split_model = cfg.model.update_split_model
    detach_split_model = cfg.model.detach_split_model
    num_workers = cfg.data.num_workers
    load = cfg.load
    load_path = None if cfg.load_path is None else Path(cfg.load_path)
    store_dataset = cfg.store_dataset
    overwrite = cfg.training.overwrite
    overwrite_eval = cfg.evaluation.overwrite
    check_files = cfg.evaluation.check_files
    train = cfg.training.train
    benchmark_every = cfg.training.benchmark_every
    full_eval = cfg.evaluation.full_eval
    full_large_eval = cfg.evaluation.full_large_eval
    indices = cfg.evaluation.indices
    relative_indices = cfg.evaluation.relative_indices
    slice_size = cfg.evaluation.slice_size
    slice_index = cfg.evaluation.slice_index
    results_path = Path(cfg.results_path).expanduser()
    extra_name = cfg.extra_name
    extra_model_name = cfg.extra_model_name
    start_time = datetime.datetime.now()
    steps = cfg.training.steps
    scheduler_type = cfg.training.scheduler_type
    lr_step = cfg.training.lr_step
    epochs = cfg.training.epochs
    log_every = cfg.training.log_every
    save_min_interval = cfg.training.save_min_interval
    compile_model = cfg.training.compile
    min_diag_std = cfg.uncertainty.min_diag_std
    set_min_std(min_diag_std)
    mcd_dropout_rate = cfg.bayesian.mcd_dropout_rate
    model_kwargs = cfg.model.get("config", {})
    # dataset = "mnist"
    # distortion_type = "inpainting_1"
    # distortion_type = "denoising_1"
    # distortion_type="super_resolution_1"

    prior_factor = cfg.bayesian.prior_factor
    posterior_init_factor = cfg.bayesian.posterior_init_factor
    kl_factor = cfg.bayesian.kl_factor
    nppc_loss = cfg.uncertainty.nppc_loss
    gram_schmidt = cfg.uncertainty.gram_schmidt
    if nppc_loss:
        assert gram_schmidt
    # kl_factor=1e-2
    # kl_factor=1

    limit_gpu_resources = True
    limit_execution_time = cfg.evaluation.fast_evaluation
    full_entropy_evaluation = cfg.evaluation.full_entropy_evaluation
    limit_param_variations = cfg.evaluation.limit_param_variations

    if cfg.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    limit_large_count = cfg.evaluation.limit_large_count
    # Load dataset-specific configs
    if cfg.data.name == "mnist":
        # dataset_config = OmegaConf.load("configs/datasets/mnist.yaml")
        assert distortion_type in {"inpainting_1", "denoising_1"}
    elif cfg.data.name == "celeba_hq_256":
        # dataset_config = OmegaConf.load("configs/datasets/celeba.yaml")
        assert distortion_type in {
            "colorization_1",
            "denoising_1",
            "inpainting_2",
            "super_resolution_1",
            "super_resolution_2",
            "super_resolution_3",
        }
        if "super_resolution" in distortion_type:
            cfg.uncertainty.uncertainty_scale = 1 / 32
    elif cfg.data.name == "flying_chairs":
        assert distortion_type in {"distorted_dataset", "augmented_distortion"}
    elif cfg.data.name == "nyu_depth_v2":
        assert distortion_type in {"distorted_dataset", "augmented_distortion"}
    else:
        raise ValueError(f"Unknown dataset: {cfg.data.name}")

    # Extract config values
    source_name = cfg.data.source_name
    destination_name = cfg.data.destination_name
    net_type = cfg.model.net_type
    img_size = cfg.data.img_size
    lr = cfg.training.lr
    batch_size = cfg.training.batch_size
    max_chunk_size = cfg.training.max_chunk_size
    uncertainty_scale = cfg.uncertainty.uncertainty_scale
    limit_gpu_resources = cfg.get("limit_gpu_resources", True)
    trainset_name = cfg.training.get("trainset_name", "train_full_set")
    debug = False

    kwargs_update = dict(trainset_name=trainset_name, lr=lr, steps=steps)

    if cfg.uncertainty.uncertainty_scale is not None:
        uncertainty_scale = cfg.uncertainty.uncertainty_scale

    print("uncertainty_scale", uncertainty_scale)
    print(
        "min_diag_std",
        min_diag_std,
        "empirical_min_std",
        postprocessing_dict["ensure_diag_std"](torch.tensor(float("-inf"))).item(),
        "empirical_min_var",
        postprocessing_dict["ensure_diag_var"](torch.tensor(float("-inf"))).item(),
    )
    # distortion_type="colorization_1"
    # distortion_type="denoising_1"
    # distortion_type = "inpainting_2"
    # distortion_type="super_resolution_2"
    # distortion_type="super_resolution_3"

    # n_dirs = 8
    # vi = False
    # mcd = False
    # distribution = "lrd"

    # Determine which dataset subsets to evaluate on.
    # Use the explicit list `evaluation.subsets` (e.g. ["valid_subset", "valid_full", "test"]).
    eval_subsets = list(getattr(cfg.evaluation, "subsets", []))
    max_eval_samples = 128
    eval_samples = 64

    disable_tqdm = is_slurm_job()
    if disable_tqdm:
        print("Disabling tqdm because it is a SLURM job")

    assert not (vi and mcd and fo)
    dropout_rate = mcd_dropout_rate if mcd else 0.0

    input_args = dict(
        data_folder=data_folder,
        store_dataset=store_dataset,
        dataset=cfg.data.name,
        distortion_type=distortion_type,
        net_type=net_type,
        img_size=img_size,
        n_dirs=n_dirs,
        lr=lr,
        vi=vi,
        fo=fo,
        mcd=mcd,
        split_model=split_model,
        detach_split_model=detach_split_model,
        split_head=split_head,
        distribution=distribution,
        gram_schmidt=gram_schmidt,
        dropout_rate=dropout_rate,
        random_seed=random_seed,
        prior_factor=prior_factor,
        posterior_init_factor=posterior_init_factor,
        compile_model=compile_model,
        trainset_name=trainset_name,
        lr_step=lr_step,
        scheduler_type=scheduler_type,
        steps=steps,
        model_kwargs=model_kwargs,
    )

    if split_model:
        assert load or load_split_model or train

    assert not (split_model and split_head)

    if dataset_sync_path is not None:
        source_dir = data_folder / source_name
        zip_path = dataset_sync_path / source_name
        destination_dir = dataset_sync_path / destination_name

        destination_dir.parent.mkdir(parents=True, exist_ok=True)

        if destination_dir.exists():
            print(f"{destination_dir} already exists. Skipping sync.")
            dataset_sync_path = data_folder
        elif not source_dir.exists():
            print(f"{source_dir} does not exist. Cannot sync dataset.")
        elif source_dir.suffix.lower() == ".zip":
            print(f"Synching {source_dir} to {zip_path}")
            shutil.copy2(source_dir, zip_path)
            print(f"Extracting {zip_path} to {destination_dir}")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(destination_dir)
            os.remove(zip_path)
            print(f"Finished syncing {source_dir} to {destination_dir}")
        else:
            print(f"Synchronizing {source_dir} to {destination_dir}")
            shutil.copytree(source_dir, destination_dir, dirs_exist_ok=True)
            print(f"Finished syncing {source_dir} to {destination_dir}")

        data_folder = dataset_sync_path

    if load_split_model:
        split_model_input_args = dict(input_args)
        split_model_input_args["distribution"] = "m"
        split_model_input_args["split_model"] = False
        split_model_input_args["gram_schmidt"] = False
        # if load_split_model:
        task_name, uncertainty_name, output_folder = get_names(
            split_model_input_args,
            debug,
            deterministic=deterministic,
            extra_name=extra_name,
            results_path=results_path,
            kl_factor=kl_factor,
            uncertainty_scale=uncertainty_scale,
            min_diag_std=min_diag_std,
        )
        base_load_path = output_folder / "checkpoint.pt"
        base_model = source.JointModel.load(
            base_load_path,
            device=device,
            **split_model_input_args,
        )

        if not update_split_model:
            for param in base_model.net.net.parameters():
                param.requires_grad = False

    else:
        base_model = None
        assert not split_model or update_split_model

    input_args["base_model"] = base_model

    if ensemble:
        load_pathes = []
        assert load
        ensemble_input_args = dict(input_args)
        for seed in cfg.training.seed:
            ensemble_input_args["random_seed"] = seed
            task_name, uncertainty_name, output_folder = get_names(
                ensemble_input_args,
                debug,
                deterministic=deterministic,
                extra_name=extra_name,
                extra_model_name=extra_model_name,
                results_path=results_path,
                kl_factor=kl_factor,
                uncertainty_scale=uncertainty_scale,
                min_diag_std=min_diag_std,
            )
            load_pathes.append(output_folder / "checkpoint.pt")

        model = source.JointModel.load_ensemble(
            load_pathes, device=device, **input_args
        )

    else:
        if load and load_path is None:
            task_name, uncertainty_name, output_folder = get_names(
                input_args,
                debug,
                deterministic=deterministic,
                extra_name=extra_name,
                extra_model_name=extra_model_name,
                distribution_extra=(
                    ("detachsplit" if detach_split_model else "split")
                    if split_model
                    else ""
                ),
                results_path=results_path,
                kl_factor=kl_factor,
                uncertainty_scale=uncertainty_scale,
                min_diag_std=min_diag_std,
            )
            load_path = output_folder / "checkpoint.pt"

        ## Define model
        ## ------------
        if load_path is None:
            model = source.JointModel(
                device=device,
                **input_args,
            )
        else:
            print("loading model from", load_path)
            model = source.JointModel.load(
                load_path,
                data_folder=data_folder,
                device=device,
                **kwargs_update,
            )
            if set(input_args.keys()).issubset(model.input_args.keys()):
                input_args = model.input_args
            else:
                missing_keys = set(input_args.keys()) - set(model.input_args.keys())
                missing_dict = {key: input_args[key] for key in missing_keys}
                print("Warning! Following keys are missing", missing_keys)
                print("Using the following values", missing_dict)
                input_args.update(model.input_args)

    hasher = hashlib.sha256()
    for t in model.net.net.state_dict().values():
        hasher.update(t.detach().cpu().numpy().tobytes())
    print(f"Model hash: {hasher.hexdigest()}")

    task_name, uncertainty_name, output_folder = get_names(
        input_args,
        debug,
        deterministic=deterministic,
        extra_name=extra_name,
        extra_model_name=extra_model_name,
        results_path=results_path,
        kl_factor=kl_factor,
        uncertainty_scale=uncertainty_scale,
        min_diag_std=min_diag_std,
        uncertainty_extra=("ensemble" if ensemble else ""),
        distribution_extra=(
            ("detachsplit" if detach_split_model else "split") if split_model else ""
        ),
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    # Get Hydra's default output directory (where .hydra is created)
    hydra_dir = Path(HydraConfig.get().runtime.output_dir)
    hydra_snapshot = hydra_dir / ".hydra"

    # Move/copy `.hydra` to your custom output folder
    new_hydra_dir = output_folder / hydra_dir.parent.name / hydra_dir.name
    shutil.copytree(hydra_snapshot, new_hydra_dir)

    checkpoint_path = output_folder / "checkpoint.pt"

    if ensemble and load and not checkpoint_path.exists():
        torch.save(model.state_dict(), checkpoint_path)

    ## Train
    ## -----
    trainer = source.JointTrainer(
        model=model,
        batch_size=batch_size,
        max_chunk_size=max_chunk_size,
        output_folder=output_folder,
        max_benchmark_samples=cfg.evaluation.max_benchmark_samples,
        eval_samples=eval_samples,
        max_eval_samples=max_eval_samples,
        uncertainty_scale=uncertainty_scale,
        num_workers=num_workers,
        deterministic=deterministic,
        kl_factor=kl_factor,
        slurm_job_id=slurm_job_id,
        nppc_loss=nppc_loss,
        dist_sample_sigmas=np.linspace(-4, 2, 17, True),
        fallback_log_prob_value=torch.tensor(float("nan")),
        fallback_svd_rotation=True,
    )
    print(input_args)
    try:
        if train:
            print("train")
            if checkpoint_path.exists():
                if overwrite:
                    print("Checkpoint exists. Overwriting.")

                    n = 0
                    new_checkpoint_path = checkpoint_path
                    while new_checkpoint_path.exists():
                        n += 1
                        new_checkpoint_path = output_folder / f"checkpoint_{n}.pt"
                    print("renamed", checkpoint_path, new_checkpoint_path)
                    checkpoint_path.rename(new_checkpoint_path)
                    try:
                        (output_folder / "checkpoint.txt").rename(
                            output_folder / f"checkpoint_{n}.txt"
                        )
                    except FileNotFoundError:
                        pass
                    try:
                        (output_folder / "index.html").rename(
                            output_folder / f"index_{n}.html"
                        )
                    except FileNotFoundError:
                        pass
                    try:
                        (output_folder / "large_logs.pt").rename(
                            output_folder / f"large_logs_{n}.pt"
                        )
                    except FileNotFoundError:
                        pass
                    try:
                        (output_folder / "code_old").rename(
                            output_folder / f"code_{n}.pt"
                        )
                    except FileNotFoundError:
                        pass
                else:
                    print("Checkpoint exists. Skipping training.")
                    train = False
        if train:
            start_time = datetime.datetime.now()
            trainer.train(
                n_steps=steps,
                n_epochs=epochs,
                log_every=log_every,
                save_min_interval=save_min_interval,
                benchmark_every=benchmark_every,
                keep_log_history=True,
                disable_tqdm=disable_tqdm,
            )
            print(f"train finished after {datetime.datetime.now() - start_time}")

        assert (
            train or load_path or ensemble
        ), "Model to evaluate must be trained or loaded"

        if eval_info is None:
            eval_info = False

        output_folder.mkdir(parents=True, exist_ok=True)

        if relative_indices or indices or full_large_eval:
            if full_large_eval:
                indices_name = "full_large_eval"
                relative_indices = None
                indices = None
            elif indices:
                indices_name = "indices_" + "_".join([str(i) for i in indices])
            else:
                indices_name = "relativeindices_" + "_".join(
                    [str(i) for i in relative_indices]
                )

            print(f"eval certain indices {indices_name}")

            for eval_subset in eval_subsets:
                start_time = datetime.datetime.now()
                print(f"eval {eval_subset}")

                logs, large_infos, parameter_names = trainer.eval(
                    subset=eval_subset,
                    info=eval_info,
                    relative_indices=relative_indices,
                    indices=indices,
                    limit_gpu_resources=limit_gpu_resources,
                    limit_storage_capacity=False,
                    limit_execution_time=limit_execution_time,
                    entropy_evaluation_samples=(
                        64 * 64
                        if not limit_execution_time and full_entropy_evaluation
                        else 0
                    ),
                    limit_param_variations=limit_param_variations,
                    direction_dist_sample=cfg.evaluation.direction_dist_sample,
                    random_dist_sample=cfg.evaluation.random_dist_sample,
                )

                large_infos["parameter_names"] = parameter_names

                print("eval finished after", datetime.datetime.now() - start_time)
                logs_path = output_folder / f"partial_{eval_subset}.pt"
                large_path = output_folder / f"partial_large_{eval_subset}.pt"

                if logs_path.exists() and not overwrite_eval:
                    log_path_n = 0
                    new_logs_path = logs_path
                    new_large_path = large_path
                    while new_logs_path.exists():
                        log_path_n += 1
                        new_logs_path = (
                            output_folder
                            / f"partial_{eval_subset}_version{log_path_n}.pt"
                        )
                        new_large_path = (
                            output_folder
                            / f"partial_large_{eval_subset}_version{log_path_n}.pt"
                        )

                    logs_path.rename(new_logs_path)
                    large_path.rename(new_large_path)

                torch.save(logs, logs_path)
                torch.save(large_infos, large_path)
                print("Saved at", logs_path)
                print("Saved at", large_path)
                if check_files:
                    try:
                        torch.load(logs_path, weights_only=False)
                        torch.load(large_path, weights_only=False)
                    except Exception as e:
                        print("Error loading logs or large infos", e)
                        raise e
                print("storage finished after", datetime.datetime.now() - start_time)
        if full_eval:
            trainer.max_benchmark_samples = None
            for eval_subset in eval_subsets:
                start_time = datetime.datetime.now()
                print(f"eval {eval_subset}")

                if slice_size is not None:
                    slice_index = slice_index or 0
                    relative_indices = slice(
                        slice_index * slice_size, (slice_index + 1) * slice_size
                    )
                    limit_large_count = (
                        None
                        if limit_large_count is None
                        else max(0, limit_large_count - slice_size * slice_index)
                    )
                    slice_extra = f"_part{slice_index}_size{slice_size}"
                else:
                    slice_extra = ""
                    relative_indices = None

                logs, _, _ = trainer.eval(
                    subset=eval_subset,
                    info=eval_info,
                    limit_gpu_resources=limit_gpu_resources,
                    limit_storage_capacity=cfg.evaluation.limit_storage_capacity,
                    limit_execution_time=limit_execution_time,
                    limit_param_variations=limit_param_variations,
                    entropy_evaluation_samples=0,
                    relative_indices=relative_indices,
                    limit_large_count=limit_large_count,
                )
                print(f"eval finished after {datetime.datetime.now() - start_time}")

                logs_path = output_folder / f"full_{eval_subset}{slice_extra}.pt"

                if logs_path.exists() and not overwrite_eval:
                    log_path_n = 0
                    new_logs_path = logs_path
                    while new_logs_path.exists():
                        log_path_n += 1
                        new_logs_path = (
                            output_folder
                            / f"full_{eval_subset}{slice_extra}_version{log_path_n}.pt"
                        )

                    logs_path.rename(new_logs_path)

                torch.save(logs, logs_path)
                print("Saved at", logs_path)
                if check_files:
                    try:
                        torch.load(logs_path, weights_only=False)
                    except Exception as e:
                        print("Error loading logs", e)
                        raise e
                print("storage finished after", datetime.datetime.now() - start_time)

    except Exception as e:
        print("Error at", datetime.datetime.now())
        print(e)
        raise e
    else:
        print("Finished at", datetime.datetime.now())


def wrapper_func(rank, n_processes, cfg):
    distrib.init_process_group("nccl", rank=rank, world_size=n_processes)
    main(cfg, rank=rank, world_size=n_processes)
    distrib.destroy_process_group()


def main_ddp_wrapper(args, n_processes=4):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    os.environ["NCCL_IB_DISABLE"] = "1"

    mp.spawn(
        wrapper_func,
        args=(n_processes, args),
        nprocs=n_processes,
        join=True,
    )


@hydra.main(config_path="./configs", config_name="config", version_base="1.3")
def main_hydra(cfg: DictConfig):
    # Convert hydra config to args namespace for compatibility
    # Hydra ensures all required parameters have values based on the schema in config.yml
    # Optional parameters are marked with "# Optional boolean" comments in the config
    # args = argparse.Namespace(**OmegaConf.to_container(cfg, resolve=True))

    n_processes = len(cfg.get("device", "").split(","))
    if n_processes == 1:
        main(cfg)
    else:
        main_ddp_wrapper(cfg, n_processes=n_processes)


if __name__ == "__main__":
    print("Current working directory:", os.getcwd())
    main_hydra()
