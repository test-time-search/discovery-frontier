import abc
import copy
import glob
import logging
import os
from pathlib import Path
import re
import shutil
from typing import Optional

import torch

from slime.utils.data import Dataset
from slime.utils.misc import load_function
from slime.utils.processing_utils import load_processor, load_tokenizer
from slime.utils.tt_prompting import build_tt_generation_prompt
from slime.utils.types import Sample

logger = logging.getLogger(__name__)


def _find_latest_database_checkpoint(load_dir: str) -> Optional[int]:
    rollout_dir = os.path.join(load_dir, "rollout")
    if not os.path.exists(rollout_dir):
        return None

    db_files = glob.glob(os.path.join(rollout_dir, "evolving_gym_database_*"))
    if not db_files:
        return None

    rollout_ids = []
    for db_file in db_files:
        match = re.search(r"evolving_gym_database_(\d+)", os.path.basename(db_file))
        if match:
            rollout_ids.append(int(match.group(1)))
    return max(rollout_ids) if rollout_ids else None


class EvolvingGymManager:
    def __init__(self, args, tokenizer):
        self.args = args
        self.tokenizer = tokenizer

        assert args.evolving_gym_initial_program and args.evolving_gym_evaluator_file, (
            "EvolvingGym needs --evolving-gym-initial-program and --evolving-gym-evaluator-file"
        )

        from openevolve.evolving_gym import SingleTaskEvolvingGym
        from slime.rollout.rm_hub.evolving_gym_rm import set_gym as set_evolving_gym_to_rm

        tt_sampler_path = getattr(args, "tt_state_sampler_path", None)
        if not tt_sampler_path:
            tt_sampler_path = os.path.join(args.save, "rollout", "tt_state_sampler.json")

        self.gym = SingleTaskEvolvingGym(
            initial_program_path=args.evolving_gym_initial_program,
            evaluation_file=args.evolving_gym_evaluator_file,
            config_path=getattr(args, "evolving_gym_config_path", None),
            config=None,
            max_concurrent_evaluations=getattr(args, "evolving_gym_max_concurrent_evals", 8),
            log_prompts=getattr(args, "evolving_gym_log_prompts", True),
            database_reinit_ratio=getattr(args, "evolving_gym_database_reinit_ratio", 0.0),
            smallest_restart_step=getattr(args, "evolving_gym_smallest_restart_step", 0),
            largest_restart_step=getattr(args, "evolving_gym_largest_restart_step", None),
            add_historical_programs=getattr(args, "evolving_gym_add_historical_programs", 0),
            reward_process_type=args.evolving_gym_reward_process_type,
            seed=args.evolving_gym_seed,
            evolving_gym_mode=getattr(args, "evolving_gym_mode", "classic"),
            tt_state_sampler_path=tt_sampler_path,
            tt_resume_checkpoint=getattr(args, "tt_resume_checkpoint", None),
            tt_target_metric=getattr(args, "tt_target_metric", None),
            tt_optimize_mode=getattr(args, "tt_optimize_mode", "maximize"),
            tt_topk_children=getattr(args, "tt_topk_children", 2),
            tt_max_buffer_size=getattr(args, "tt_max_buffer_size", 1000),
            tt_lineage_blocking=getattr(args, "tt_lineage_blocking", True),
            tt_batch_size=getattr(args, "rollout_batch_size", 1),
            tt_execution_evidence_v2_enabled=getattr(
                args,
                "tt_execution_evidence_v2_enabled",
                False,
            ),
            tt_gpu_phased_verifier=bool(
                getattr(args, "tt_gpu_phased_verifier", False)
            ),
            tt_execution_evidence_model=(
                os.path.basename(
                    str(getattr(args, "hf_checkpoint", "")).rstrip(os.sep)
                )
                or None
            ),
            tt_parent_selector=getattr(args, "tt_parent_selector", None),
            tt_puct_c=getattr(args, "tt_puct_c", None),
            tt_puct_normalization=getattr(args, "tt_puct_normalization", None),
            tt_allocation_type=getattr(args, "tt_allocation_type", None),
            tt_lineage_weighting=getattr(args, "tt_lineage_weighting", "inverse_depth"),
            tt_lc_lambda=getattr(args, "tt_lc_lambda", None),
            tt_allocation_lambda_policy_json=getattr(
                args, "tt_allocation_lambda_policy_json", None
            ),
            tt_total_rollouts=getattr(args, "num_rollout", None),
            tt_dft_r_target=getattr(args, "tt_dft_r_target", None),
            tt_dft_frontier_prior_c=getattr(args, "tt_dft_frontier_prior_c", 0.5),
        )

        if getattr(self.args, "evolving_gym_record", False):
            self.gym.enable_recording(getattr(self.args, "evolving_gym_record_dir", "gym_records"))

        # Make gym accessible to RM in this process.
        set_evolving_gym_to_rm(self.gym)

    def shutdown(self):
        if getattr(self, "gym", None) is not None:
            self.gym.shutdown()

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass

    def _ensure_initialized(self):
        if not getattr(self.gym, "_initialized", False):
            self.gym.initialize_sync()

    def _build_sample(self, prompt_dict, parent_program, tt_context) -> Sample:
        system_txt = prompt_dict.get("system") or ""
        user_txt = prompt_dict.get("user") or ""
        renderer_style = getattr(self.args, "tt_renderer_style", None)

        messages = []
        if system_txt:
            messages.append({"role": "system", "content": system_txt})
        if not user_txt:
            raise RuntimeError("EvolvingGym prompt user message is empty.")
        messages.append({"role": "user", "content": user_txt})

        if renderer_style:
            prompt_str = build_tt_generation_prompt(
                messages, renderer_style, self.tokenizer
            )
        else:
            if not self.args.apply_chat_template:
                raise RuntimeError(
                    "EvolvingGym requires either --apply-chat-template or --tt-renderer-style in current integration."
                )
            prompt_str = self.tokenizer.apply_chat_template(messages, None, tokenize=False, add_generation_prompt=True)

        return Sample(
            prompt=prompt_str,
            label=None,
            metadata={
                "parent_program": parent_program,
                "evolving_gym": True,
                "rm_type": "evolving-gym",
                "tt_context": tt_context,
            },
        )

    def get_sample(self) -> Sample:
        self._ensure_initialized()
        prompt_dict, parent_program, tt_context = self.gym.problem_generator()
        return self._build_sample(prompt_dict, parent_program, tt_context)

    def get_samples(self, num_samples: int) -> list[Sample]:
        self._ensure_initialized()
        if num_samples <= 0:
            return []

        if (
            getattr(self.args, "evolving_gym_mode", "classic") == "tt_discover"
            and (
                getattr(self.args, "tt_parent_selector", None) is not None
                or getattr(self.args, "tt_lineage_blocking", True)
            )
            and num_samples > 1
        ):
            generated = self.gym.problem_generator_batch(num_samples)
            return [
                self._build_sample(prompt_dict, parent_program, tt_context)
                for prompt_dict, parent_program, tt_context in generated
            ]

        return [self.get_sample() for _ in range(num_samples)]

    def begin_tt_execution_rollout(self, rollout_id: int) -> None:
        self._ensure_initialized()
        self.gym.begin_tt_execution_rollout(
            rollout_id=rollout_id,
            run_id=os.path.basename(str(getattr(self.args, "save", "")).rstrip(os.sep)) or None,
            expected_rollouts_per_parent=getattr(self.args, "n_samples_per_prompt", 1),
            requested_parent_batch_size=getattr(self.args, "rollout_batch_size", 1),
            evidence_output_root=getattr(self.args, "save", None),
            staged=bool(getattr(self.args, "tt_gpu_phased_verifier", False)),
        )

    def build_tt_execution_sample_metadata(self, tt_context, rollout_idx_within_parent: int):
        return self.gym.build_tt_execution_sample_metadata(
            tt_context,
            rollout_idx_within_parent,
        )


class DataSource(abc.ABC):
    @abc.abstractmethod
    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        """
        Return num_samples samples
        """

    @abc.abstractmethod
    def add_samples(self, samples: list[list[Sample]]):
        """
        Add samples to the data source
        """

    @abc.abstractmethod
    def save(self, rollout_id):
        """
        Save the state of the data source
        """

    @abc.abstractmethod
    def load(self, rollout_id=None):
        """
        Load the state of the data source
        """

    @abc.abstractmethod
    def __len__(self) -> int:
        """
        Length of the data source. May change when samples are added/fetched.
        """


# TODO may further refactor data-loading part later
class RolloutDataSource(DataSource):
    def __init__(self, args):
        self.args = args

        self.epoch_id = 0
        self.sample_group_index = 0
        self.sample_index = 0
        self.sample_offset = 0
        # TODO remove this
        self.metadata = {}
        self.evolving_gym_manager = None

        if args.rollout_global_dataset:
            tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
            processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

            # TODO move (during the refactor)
            if (d := args.dump_details) is not None:
                tokenizer.save_pretrained(Path(d) / "tokenizer")
                if processor:
                    processor.save_pretrained(Path(d) / "processor")

            self.dataset = Dataset(
                args.prompt_data,
                tokenizer=tokenizer,
                processor=processor,
                max_length=args.rollout_max_prompt_len,
                prompt_key=args.input_key,
                multimodal_keys=args.multimodal_keys,
                label_key=args.label_key,
                metadata_key=args.metadata_key,
                tool_key=args.tool_key,
                apply_chat_template=args.apply_chat_template,
                apply_chat_template_kwargs=args.apply_chat_template_kwargs,
                seed=args.rollout_seed,
            )
            if self.args.rollout_shuffle:
                self.dataset.shuffle(self.epoch_id)
        elif getattr(args, "evolving_gym", False):
            self.dataset = None
            tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
            self.evolving_gym_manager = EvolvingGymManager(args, tokenizer)
        else:
            self.dataset = None

    def get_samples(self, num_samples):
        # TODO further improve code
        if self.dataset is not None:
            if self.sample_offset + num_samples <= len(self.dataset):
                prompt_samples = self.dataset.samples[self.sample_offset : self.sample_offset + num_samples]
                self.sample_offset += num_samples
            else:
                prompt_samples = self.dataset.samples[self.sample_offset :]
                num_samples -= len(prompt_samples)
                self.epoch_id += 1
                if self.args.rollout_shuffle:
                    self.dataset.shuffle(self.epoch_id)
                prompt_samples += self.dataset.samples[:num_samples]
                self.sample_offset = num_samples
        elif self.evolving_gym_manager is not None:
            prompt_samples = self.evolving_gym_manager.get_samples(num_samples)
        else:
            prompt_samples = [Sample() for _ in range(num_samples)]

        samples = []
        for prompt_sample in prompt_samples:
            group = []
            for rollout_idx in range(self.args.n_samples_per_prompt):
                sample = copy.deepcopy(prompt_sample)
                sample.group_index = self.sample_group_index
                sample.index = self.sample_index
                if self.evolving_gym_manager is not None:
                    execution_meta = self.evolving_gym_manager.build_tt_execution_sample_metadata(
                        (sample.metadata or {}).get("tt_context"),
                        rollout_idx,
                    )
                    if execution_meta is not None:
                        sample.metadata = sample.metadata or {}
                        sample.metadata["tt_context"] = {
                            **((sample.metadata or {}).get("tt_context") or {}),
                            **execution_meta,
                        }
                self.sample_index += 1
                group.append(sample)
            self.sample_group_index += 1
            samples.append(group)
        return samples

    def add_samples(self, samples: list[list[Sample]]):
        raise RuntimeError(f"Cannot add samples to {self.__class__.__name__}. This is a read-only data source.")

    def save(self, rollout_id):
        checkpoint_enabled = bool(getattr(self.args, "tt_checkpoint_enabled", False)) or (
            os.environ.get("TT_CHECKPOINT_ENABLED") == "1"
        )
        if checkpoint_enabled:
            return self._save_tt_checkpoint(rollout_id)
        if getattr(self.args, "evolving_gym", False):
            database_path = os.path.join(self.args.save, f"rollout/evolving_gym_database_{rollout_id}")
            os.makedirs(os.path.dirname(database_path), exist_ok=True)
            gym = self.evolving_gym_manager.gym
            gym.database.save(database_path, rollout_id)
            tt_sampler = getattr(gym, "_tt_sampler", None)
            if tt_sampler is not None:
                tt_sampler.flush()
                logger.info("Flushed TT state sampler at rollout checkpoint %s", rollout_id)
        elif not self.args.rollout_global_dataset:
            return

        state_dict = {
            "sample_offset": self.sample_offset,
            "epoch_id": self.epoch_id,
            "sample_group_index": self.sample_group_index,
            "sample_index": self.sample_index,
            "metadata": self.metadata,
        }
        path = os.path.join(self.args.save, f"rollout/global_dataset_state_dict_{rollout_id}.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state_dict, path)

    def _save_tt_checkpoint(self, rollout_id):
        from openevolve.evolving_gym.execution_evidence import EvidenceContractError
        from openevolve.evolving_gym.resume_evidence import save_resume_evidence

        if self.evolving_gym_manager is None:
            raise ValueError("TT checkpoint requires the evolving-gym data source")
        gym = self.evolving_gym_manager.gym
        sampler = getattr(gym, "_tt_sampler", None)
        if sampler is None or not gym._initialized:
            raise RuntimeError("Cannot checkpoint an uninitialized TT search")
        if gym._tt_execution.active or gym._tt_phased_execution_staged:
            raise RuntimeError("TT checkpoint requires a completed rollout boundary")
        if getattr(self, "buffer", None):
            raise RuntimeError("TT checkpoint requires a drained rollout sample buffer")
        if gym.database.temp_programs:
            raise RuntimeError("TT checkpoint requires a drained database temporary buffer")
        paths = {
            "database": f"rollout/evolving_gym_database_{rollout_id}",
            "sampler": f"rollout/tt_state_sampler_{rollout_id}.json",
            "datasource": f"rollout/global_dataset_state_dict_{rollout_id}.pt",
            "evidence": f"rollout/tt_evidence_state_{rollout_id}.json",
        }
        for relative_path in paths.values():
            if os.path.exists(os.path.join(self.args.save, relative_path)):
                raise FileExistsError(f"Refusing to overwrite TT checkpoint artifact: {relative_path}")
        try:
            paths["evidence"] = save_resume_evidence(gym, self.args.save, rollout_id)
        except EvidenceContractError as exc:
            # Evidence recording remains nonfatal for normal fresh training. An
            # incomplete prefix cannot be published as a resumable checkpoint.
            logger.error("TT_CHECKPOINT_UNAVAILABLE rollout_id=%s reason=%s", rollout_id, exc)
            return {"checkpoint_status": "unavailable", "rollout_id": rollout_id, "reason": str(exc)}
        database_digest = self._save_tt_database_snapshot(gym.database, paths["database"])
        sampler.save_resume_snapshot(os.path.join(self.args.save, paths["sampler"]))
        state_dict = {
            "schema_version": "tt_datasource_resume_v1",
            "rollout_id": rollout_id,
            "sample_offset": self.sample_offset,
            "epoch_id": self.epoch_id,
            "sample_group_index": self.sample_group_index,
            "sample_index": self.sample_index,
            "metadata": self.metadata,
            "initial_program_id": gym._initial_program_id,
            "sampler_state_sha256": sampler.resume_state_sha256(),
            "database_state_sha256": database_digest,
            "gym_contract": {
                "optimize_mode": gym.tt_optimize_mode,
                "target_metric": gym.tt_target_metric,
                "lineage_blocking": gym.tt_lineage_blocking,
            },
        }
        path = os.path.join(self.args.save, paths["datasource"])
        with open(path, "xb") as stream:
            torch.save(state_dict, stream)
            stream.flush()
            os.fsync(stream.fileno())
        logger.info(
            "TT checkpoint search saved: rollout_id=%s sampler_state_sha256=%s "
            "database_state_sha256=%s "
            "sample_group_index=%s sample_index=%s",
            rollout_id, state_dict["sampler_state_sha256"], database_digest,
            self.sample_group_index, self.sample_index,
        )
        return paths

    def _save_tt_database_snapshot(self, database, relative_path):
        """Save a self-contained ledger without rewriting live artifact references."""
        database_digest = database.resume_state_sha256()
        destination = Path(self.args.save, relative_path).resolve()
        snapshot = copy.copy(database)
        snapshot.programs = dict(database.programs)
        for program_id, program in database.programs.items():
            if not program.artifact_dir:
                continue
            if not program_id or program_id in {".", ".."} or Path(program_id).name != program_id:
                raise ValueError(f"Unsafe program artifact directory ID: {program_id!r}")
            source = Path(program.artifact_dir)
            if source.is_symlink() or not source.is_dir():
                raise ValueError(f"TT program artifact directory is missing or not regular: {source}")
            contents = list(source.rglob("*"))
            if any(
                item.is_symlink() or not (item.is_file() or item.is_dir()) for item in contents
            ) or not any(item.is_file() for item in contents):
                raise ValueError(f"TT program artifact directory is empty or contains symlinks: {source}")
            target = destination / "artifacts" / program_id
            shutil.copytree(source, target)
            cloned_program = copy.copy(program)
            cloned_program.artifact_dir = str(target)
            snapshot.programs[program_id] = cloned_program
        # The existing serializer handles bulk or programs/*.json format. Its
        # loader only visits that format, never the separate artifacts directory.
        if snapshot.resume_state_sha256() != database_digest:
            raise ValueError("TT database snapshot changed the live ledger state")
        # Keep the DB's native last_iteration. The completed rollout boundary is
        # recorded independently in the datasource snapshot and bundle manifest.
        snapshot.save(str(destination))
        return database_digest

    def load(self, rollout_id=None):
        if getattr(self.args, "tt_resume_checkpoint", None):
            return self._load_tt_checkpoint(rollout_id)
        if self.args.load is None:
            if getattr(self.args, "evolving_gym", False) and self.evolving_gym_manager is not None:
                self.evolving_gym_manager._ensure_initialized()
            return None

        detected_rollout_id = None
        if rollout_id == -1 and getattr(self.args, "evolving_gym", False):
            detected_rollout_id = _find_latest_database_checkpoint(self.args.load)
            if detected_rollout_id is None:
                logger.info("No evolving-gym database checkpoint found, initializing database.")
                self.evolving_gym_manager._ensure_initialized()
                return None
            rollout_id = detected_rollout_id

        if getattr(self.args, "evolving_gym", False):
            database_path = os.path.join(self.args.load, f"rollout/evolving_gym_database_{rollout_id}")
            if os.path.exists(database_path):
                self.evolving_gym_manager.gym.database.load(database_path)
                self.evolving_gym_manager.gym._initialized = True
            else:
                logger.info(f"Evolving gym database {database_path} does not exist, initializing database.")
                self.evolving_gym_manager._ensure_initialized()
                return detected_rollout_id

        if not self.args.rollout_global_dataset and self.evolving_gym_manager is None:
            return detected_rollout_id

        path = os.path.join(self.args.load, f"rollout/global_dataset_state_dict_{rollout_id}.pt")
        if not os.path.exists(path):
            logger.info(f"Checkpoint {path} does not exist.")
            return detected_rollout_id

        logger.info(f"load metadata from {path}")
        logger.info(f"load metadata: {self.metadata}")
        state_dict = torch.load(path)
        self.sample_offset = state_dict.get("sample_offset", 0)
        self.epoch_id = state_dict.get("epoch_id", 0)
        self.sample_group_index = state_dict.get("sample_group_index", 0)
        self.sample_index = state_dict.get("sample_index", 0)
        self.metadata = state_dict.get("metadata", {})

        if self.args.rollout_global_dataset and self.args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)

        return detected_rollout_id

    def _load_tt_checkpoint(self, rollout_id=None):
        from openevolve.evolving_gym.resume_evidence import restore_resume_evidence
        from slime.utils.tt_checkpoint import atomic_json, member_path

        if self.evolving_gym_manager is None:
            raise ValueError("TT checkpoint requires the evolving-gym data source")
        gym = self.evolving_gym_manager.gym
        manifest = gym._tt_resume_manifest
        if manifest is None:
            raise RuntimeError("TT search must be constructed from its committed checkpoint")
        saved_rollout = manifest["rollout_id"]
        if rollout_id is not None and rollout_id != saved_rollout:
            raise ValueError(f"TT requested rollout {rollout_id} differs from checkpoint {saved_rollout}")
        run_dir = manifest["run_dir"]
        if Path(self.args.save).resolve() != Path(run_dir).resolve():
            raise ValueError("TT resume must continue writing to the original run directory")
        path = os.path.join(run_dir, manifest["search_paths"]["datasource"])
        state_dict = torch.load(path, map_location="cpu", weights_only=False)
        if (
            state_dict.get("schema_version") != "tt_datasource_resume_v1"
            or state_dict.get("rollout_id") != saved_rollout
        ):
            raise ValueError("TT datasource snapshot does not match the committed rollout")
        database_digest = gym.database.resume_state_sha256()
        if database_digest != state_dict["database_state_sha256"]:
            raise ValueError("Restored TT database differs from the saved ledger state")
        if state_dict["gym_contract"] != {
            "optimize_mode": gym.tt_optimize_mode,
            "target_metric": gym.tt_target_metric,
            "lineage_blocking": gym.tt_lineage_blocking,
        }:
            raise ValueError("TT checkpoint objective/prompt/lineage configuration changed")
        for field in ("sample_offset", "epoch_id", "sample_group_index", "sample_index"):
            if type(state_dict[field]) is not int or state_dict[field] < 0:
                raise ValueError(f"Invalid TT datasource checkpoint counter: {field}")
            setattr(self, field, state_dict[field])
        self.metadata = state_dict["metadata"]
        gym._initial_program_id = state_dict["initial_program_id"]
        if gym._initial_program_id not in gym.database.programs:
            raise ValueError("TT checkpoint initial program is absent from its database")
        restored_digest = gym._tt_sampler.resume_state_sha256()
        if restored_digest != state_dict["sampler_state_sha256"]:
            raise ValueError("Restored TT sampler differs from checkpoint search state")
        restore_resume_evidence(gym, run_dir, saved_rollout)
        # Restore every component and validate linkage before replacing mutable live JSON.
        gym._tt_sampler.write_live_state()
        if self.args.rollout_global_dataset and self.args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)
        sampler = gym._tt_sampler
        restored_digest = sampler.resume_state_sha256()
        if restored_digest != state_dict["sampler_state_sha256"]:
            raise ValueError("TT search changed while completing checkpoint restoration")
        database_digest = gym.database.resume_state_sha256()
        if database_digest != state_dict["database_state_sha256"]:
            raise ValueError("TT database changed while completing checkpoint restoration")
        atomic_json(member_path(
            Path(run_dir),
            f"resume/invocations/{self.args.tt_launch_run_id}/search_state.json",
        ), {
            "schema_version": "tt_resume_search_state_v1",
            "status": "matched",
            "rollout_id": saved_rollout,
            "next_rollout_id": saved_rollout + 1,
            "sampler_state_sha256": restored_digest,
            "database_state_sha256": database_digest,
            "sample_counters": {
                name: getattr(self, name)
                for name in ("sample_offset", "epoch_id", "sample_group_index", "sample_index")
            },
            "program_count": len(gym.database.programs),
            "database_last_iteration": gym.database.last_iteration,
            "ledger_count": len(gym._tt_execution_evidence_v2_state_ledger),
            "sampler_state_count": len(sampler.iter_states()),
            "sampler_bundle_count": len(sampler._ftba_bundle_records),
            "sampler_total_visits": sampler._T,
            "sampler_profile": {
                "parent_selector": sampler.cfg.parent_selector,
                "allocation_type": sampler.cfg.allocation_type,
                "canonical_dft_profile": sampler._canonical_dft_profile,
                "configuration": sampler._resume_configuration(),
            },
            "initial_program_id": gym._initial_program_id,
        })
        logger.info(
            "TT checkpoint search restored: rollout_id=%s next_rollout_id=%s "
            "sampler_state_sha256=%s database_state_sha256=%s sample_group_index=%s sample_index=%s",
            saved_rollout, saved_rollout + 1, restored_digest, database_digest,
            self.sample_group_index, self.sample_index,
        )
        return saved_rollout

    def __len__(self) -> int:
        return len(self.dataset) if self.dataset is not None else 0

    def shutdown(self) -> None:
        manager = getattr(self, "evolving_gym_manager", None)
        if manager is None:
            return
        manager.shutdown()
        self.evolving_gym_manager = None

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass


class RolloutDataSourceWithBuffer(RolloutDataSource):
    def __init__(self, args):
        super().__init__(args)
        self.buffer = []
        if self.args.buffer_filter_path is None:
            self.buffer_filter = pop_first
        else:
            self.buffer_filter = load_function(self.args.buffer_filter_path)

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        """
        Return num_samples samples
        """

        samples = self._get_samples_from_buffer(num_samples)
        num_samples -= len(samples)

        if num_samples == 0:
            return samples

        samples += super().get_samples(num_samples=num_samples)
        return samples

    def _get_samples_from_buffer(self, num_samples: int) -> list[list[Sample]]:
        if len(self.buffer) == 0 or num_samples == 0:
            return []

        samples = self.buffer_filter(self.args, None, self.buffer, num_samples)
        return samples

    def add_samples(self, samples: list[list[Sample]]):
        """
        Add a sample group to buffer.
        """
        if not samples:
            return
        assert isinstance(samples, list), f"samples must be a list, got {type(samples)}"
        assert isinstance(samples[0], list), f"the elements of samples must be list, got {type(samples[0])}"
        for i in range(0, len(samples)):
            assert (
                len(samples[i]) == self.args.n_samples_per_prompt
            ), f"the length of the elements of samples must be equal to n_samples_per_prompt, got {len(samples[i])} != {self.args.n_samples_per_prompt}"
            group = samples[i]  # type: ignore
            self.buffer.append(group)

    # TODO remove
    def update_metadata(self, metadata: dict):
        self.metadata.update(metadata)

    # TODO remove
    def get_metadata(self):
        return self.metadata

    def get_buffer_length(self):
        return len(self.buffer)


def pop_first(args, rollout_id, buffer: list[list[Sample]], num_samples: int) -> list[list[Sample]]:
    num_to_pop = min(len(buffer), num_samples)
    samples = buffer[:num_to_pop]
    del buffer[:num_to_pop]
    return samples
