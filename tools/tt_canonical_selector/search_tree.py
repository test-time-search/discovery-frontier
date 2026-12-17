"""V2-only search-tree build and offline redraw entry points."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Sequence

from .common import CanonicalSelectorError
from .search_tree_model import SCHEMA_VERSION, TOOL_VERSION, comparison_contract, project_run
from .search_tree_source import TreeSourceChanged, assert_source_unchanged, iter_tree_attempts, prepare_tree_source

TABLES = ("nodes", "edges", "offspring", "snapshots", "rollouts")


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return "sha256:"+h.hexdigest()


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def tool_provenance():
    root=Path(__file__).resolve().parents[2]
    try:
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        revision=None
    files=sorted(Path(__file__).parent.glob("search_tree*"))
    files += [Path(__file__).parent/name for name in ("evidence.py","genealogy.py","derive.py","plot_style.py","history_observations.py","execution_evidence_adapter.py")]
    files += [root/"tools/tt_resume_check.py"]
    files += [root/"openevolve_adapted/openevolve/evolving_gym/execution_evidence.py"]
    files += [root/"openevolve_adapted/openevolve/evolving_gym/execution_evidence_registry.py"]
    return {"version":TOOL_VERSION,"git_revision":revision,"files":{str(p.relative_to(root)):digest(p) for p in files if p.is_file()}}


def build_bundle(runs, *, through_rollout=None, require_complete_run=False, direction=None):
    """Retry discovery/projection once, and only when the source actually moved."""
    for retry in range(2):
        try:
            sources=[prepare_tree_source(path,through_rollout,require_complete_run) for _,path in runs]
            ids=[s.run_id for s in sources]
            if len(ids)!=len(set(ids)):
                raise CanonicalSelectorError("duplicate logical run_id: do not supply the same run twice or merge resumed leaves")
            projected=[project_run(s,iter_tree_attempts(s),label=label,direction=direction) for (label,_),s in zip(runs,sources,strict=True)]
            for source in sources:
                assert_source_unchanged(source)
            return {"schema_version":SCHEMA_VERSION,"tool_version":TOOL_VERSION,"runs":projected,
                    "comparison":comparison_contract(projected),"read_retry_count":retry}, sources
        except TreeSourceChanged:
            if retry:
                raise TreeSourceChanged("V2 source changed during both reads; regenerate when the registry is stable")
    raise AssertionError("unreachable")


def write_artifacts(bundle, out_dir, *, plots=True, split_data=False):
    """Publish to a new directory; never overwrite evidence or old reports."""
    from .search_tree_html import write_html
    from .search_tree_plot import render_plots
    out=Path(out_dir).expanduser().absolute()
    if out.exists():
        raise CanonicalSelectorError(f"output already exists; choose a new output directory: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=f".{out.name}.",dir=out.parent))
    try:
        write_json(staging/"bundle.json",bundle)
        tables=staging/"tables"
        tables.mkdir()
        table_counts={}
        for name in TABLES:
            count=0
            with (tables/f"{name}.jsonl").open("w",encoding="utf-8") as stream:
                for run in bundle["runs"]:
                    for row in run[name]:
                        stream.write(json.dumps({"run_id":run["run_id"],**row},ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n")
                        count+=1
            table_counts[name]=count
        # A small flat table can be imported without interpreting JSON columns.
        with (tables/"rollout_summary.csv").open("w",newline="",encoding="utf-8") as stream:
            fields=["run_id","method","history_observation_policy","rollout_id","raw_best","best_so_far","breakthrough_gain","candidate","pool","selected","offspring","completed","infra","inserted","retained"]
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            for run in bundle["runs"]:
                for row in run["rollouts"]:
                    writer.writerow({**{k:run.get(k) for k in fields[:3]},**{k:row.get(k) for k in fields[3:7]},**{k:row["counts"].get(k) for k in fields[7:]}})
        write_html(bundle,staging/"index.html",split_data=split_data)
        plot_manifest=render_plots(bundle,staging/"figures") if plots else {"status":"not_requested","files":[]}
        # All exported references are relative to the artifact directory.
        def relative(value):
            if isinstance(value,str) and value.startswith(str(staging)):
                return str(Path(value).relative_to(staging))
            if isinstance(value,list): return [relative(v) for v in value]
            if isinstance(value,dict): return {k:relative(v) for k,v in value.items()}
            return value
        manifest={"schema_version":SCHEMA_VERSION,"tool":tool_provenance(),"input_schema":"execution_evidence_v2",
                  "runs":[{k:r[k] for k in ("run_id","label","method","task","history_observation_policy","scope","coverage","source","capabilities","recorded_run","configuration_id")} for r in bundle["runs"]],
                  "tables":table_counts,"plots":{"base_dir":"figures",**relative(plot_manifest)},"read_retry_count":bundle["read_retry_count"],
                  "files":{str(p.relative_to(staging)):digest(p) for p in sorted(staging.rglob("*")) if p.is_file()}}
        write_json(staging/"manifest.json",manifest)
        os.rename(staging,out)
        return manifest
    finally:
        if staging.exists(): shutil.rmtree(staging)


def load_bundle(input_dir):
    root=Path(input_dir).expanduser().resolve()
    manifest_path=root/"manifest.json"
    if not manifest_path.is_file():
        raise CanonicalSelectorError("plot expects a V2 search-tree build directory with manifest.json and bundle.json")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") == "dashboard_search_tree_v1":
        # Dashboard viewers keep the same projection compressed, one run per
        # page. Permit the existing static renderer to use that verified data.
        for name, field in (("bundle.json.gz", "bundle_sha256"), ("index.html", "page_sha256")):
            path = root / name
            if path.is_symlink() or not path.is_file() or digest(path) != "sha256:" + str(manifest.get(field)):
                raise CanonicalSelectorError(f"derived artifact integrity failure: {name}")
        with gzip.open(root / "bundle.json.gz", "rt", encoding="utf-8") as stream:
            bundle = json.load(stream)
        if bundle.get("schema_version") != SCHEMA_VERSION:
            raise CanonicalSelectorError("unsupported search-tree bundle schema")
        return bundle
    if manifest.get("schema_version")!=SCHEMA_VERSION or "bundle.json" not in manifest.get("files",{}):
        raise CanonicalSelectorError("legacy plot input is unsupported; rebuild from execution_evidence_v2")
    for name, expected in manifest["files"].items():
        path=root/name
        if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink() or not path.is_file() or digest(path)!=expected:
            raise CanonicalSelectorError(f"derived artifact integrity failure: {name}")
    bundle=json.loads((root/"bundle.json").read_text(encoding="utf-8"))
    if bundle.get("schema_version")!=SCHEMA_VERSION:
        raise CanonicalSelectorError("unsupported search-tree bundle schema")
    return bundle


def _run_spec(value):
    label,sep,path=value.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError("run must be LABEL=RUN_OR_V2_ROOT_OR_COMPLETE_LEAF")
    return label,Path(path)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    build=sub.add_parser("build",help="verify a V2 prefix and build offline views")
    build.add_argument("--run",type=_run_spec,action="append",required=True)
    build.add_argument("--out-dir",type=Path,required=True)
    build.add_argument("--through-rollout",type=int)
    build.add_argument("--require-complete-run",action="store_true")
    build.add_argument("--metric",choices=["raw_score"],default="raw_score")
    build.add_argument("--direction",choices=["minimize","maximize"])
    build.add_argument("--split-data",action="store_true",help="load node details on demand from adjacent static files")
    build.add_argument("--no-plots",action="store_true",help="omit static rendering for a data/HTML-only build")
    plot=sub.add_parser("plot",help="redraw verified derived data without reopening source evidence")
    plot.add_argument("--input-dir",type=Path,required=True)
    plot.add_argument("--out-dir",type=Path,required=True)
    plot.add_argument("--rollout",type=int,action="append")
    plot.add_argument("--format",choices=["svg","pdf"],action="append")
    return p


def main(argv:Sequence[str]|None=None):
    import sys
    arguments=list(sys.argv[1:] if argv is None else argv)
    retired={"--raw-score-filter","--eligible-only","--include-ineligible","--max-candidates"}
    if any(a.split("=",1)[0] in retired for a in arguments):
        parser().error("legacy search-tree filters are retired: migrate to V2 build; task-valid zero and missing evidence cannot be filtered into different semantics")
    args=parser().parse_args(arguments)
    try:
        if args.command=="build":
            bundle,sources=build_bundle(args.run,through_rollout=args.through_rollout,require_complete_run=args.require_complete_run,direction=args.direction)
            # Final registry check immediately before publishing the immutable view.
            for source in sources: assert_source_unchanged(source)
            manifest=write_artifacts(bundle,args.out_dir,plots=not args.no_plots,split_data=args.split_data)
            print(json.dumps({"out_dir":str(args.out_dir.resolve()),"runs":len(bundle["runs"]),"tables":manifest["tables"]}))
        else:
            from .search_tree_plot import render_plots
            bundle=load_bundle(args.input_dir)
            if args.out_dir.exists():
                raise CanonicalSelectorError("plot output exists; choose a new output directory")
            if args.rollout and any(r<0 for r in args.rollout):
                raise CanonicalSelectorError("rollout must be nonnegative")
            result=render_plots(bundle,args.out_dir,rollouts=args.rollout,formats=tuple(args.format or ("svg","pdf")))
            bundle_path = args.input_dir/"bundle.json"
            if not bundle_path.is_file():
                bundle_path = args.input_dir/"bundle.json.gz"
            write_json(args.out_dir/"manifest.json",{"source_bundle_sha256":digest(bundle_path),"tool":tool_provenance(),"plots":result})
            print(json.dumps({"out_dir":str(args.out_dir.resolve()),"status":"complete"}))
    except (CanonicalSelectorError,ValueError,OSError) as exc:
        parser().exit(2,f"search-tree: {exc}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
