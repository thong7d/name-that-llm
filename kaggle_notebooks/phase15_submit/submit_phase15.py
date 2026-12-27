"""Phase 15 Offline Submission: Phase 14 (0.723 LB) + Qwen3.8-27B NF4 e162 Reader (isolated offline wheel re-exec, w=0.35 in Stage 1 base) + Dual Hot-Cache Claude-5 5-Class Bi-Cluster Specialists (Phi-4 + Qwen3-14B, lam=0.25) + 3-Family Bi-Cluster Readers (Phi-4 + Qwen3-14B + Mistral-24B NF4) + Hot-Cache Gemini-Flash 3-Class Specialist + Matched 95-Feat Hybrid GLM (0.2598, w=0.45, top 40%) + Aligned ATLAS + Gated Sibling Residual (0.10) + Proven TF-IDF Exact 2^18 Prompt-DP."""

import gc
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.special import softmax

RUN_START = time.time()
MAX_RUNTIME_S = 31200.0  # 8h40m budget out of 9h Kaggle limit

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
TEMP_BASE = Path("/kaggle/temp") if Path("/kaggle").exists() else Path("/tmp")
TMP_DIR = TEMP_BASE / "ntl_phase15_preds"
SEGRUN_DIR = TEMP_BASE / "ntl_phase15_segrun"
TMP_DIR.mkdir(parents=True, exist_ok=True)
SEGRUN_DIR.mkdir(parents=True, exist_ok=True)

repo_dir = next(
    (p.parent.parent for p in INPUT_ROOT.rglob("competition.yaml") if (p.parent.parent / "src" / "config.py").exists()),
    None,
)
if repo_dir is None:
    repo_dir = WORK_DIR / "_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    for zp in INPUT_ROOT.rglob("*.zip"):
        if "ntl-repo" in str(zp):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(repo_dir)

sys.path.insert(0, str(repo_dir))
from src.config import get_label_to_lab, load_config  # noqa: E402
from src.eval.metrics import evaluate_oof_simulated_test  # noqa: E402
from src.inference.label_alignment import align_probs_to_labels, verify_canary_alignment  # noqa: E402
from src.inference.validate_submission import validate_submission  # noqa: E402
from src.models.bicluster_reader import apply_bicluster_family_specialist, log_softmax_np  # noqa: E402
from src.models.glm_streaming import (  # noqa: E402
    add_glm_delta_features,
    apply_guarded_glm_fable_blend,
    extract_paired_token_features,
    fit_predict_glm_hybrid_cv,
    select_glm_priority_indices,
)
from src.models.sparse_svc import predict_from_saved_openpool_svc, run_cv  # noqa: E402
from src.postproc.blend import blend_log_probs  # noqa: E402
from src.postproc.calibration import apply_temperature, fit_nested_logloss_weights, fit_per_model_temperatures_oof  # noqa: E402
from src.postproc.pipeline import run_tang3_postproc  # noqa: E402
from src.postproc.prompt_matching import capped_agglomerative_clustering, tfidf_prompt_similarity  # noqa: E402
from src.postproc.sibling_residual import GatedSiblingStyleResidual  # noqa: E402

SEGRUN_FILES_JSON = '{"run_pipeline.py": "\\"\\"\\"Score texts under a big GLM model that ships as layer-segment GGUFs, with ntl-segrun.\\n\\nS14 copy (docs/12 \\u00a72.15): run_pipeline_s13.py (frozen, the S13 payload) + --shrink-min. Without --shrink-min\\nit does exactly what run_pipeline_s13.py does.\\nS13 (docs/12 \\u00a72.12): run_pipeline_s12.py + the per-text user-turn prefix of src/segrun/run_pipeline.py\\n(--prefix with \'{user}\' and --user-template, functions copied verbatim).\\n\\n--shrink-min N (S14): the input CSV is in priority order (the caller ranks it). When the projection of the rest\\ndoes not fit the budget, instead of stopping, the call keeps only the first m texts (the largest m >= N whose rest\\nfits, with a 10 % margin) for the remaining segments: the token file is rewritten with those m, and ntl-segrun\\nreads the first m texts of the state file (it holds the texts in order and may hold more than requested), so the\\nkept texts get exactly the scores they would have had. It may shrink again after a later segment. Only with one\\nchunk and without --pack (otherwise it stops as before). If not even N fit, exit code 3 as before.\\nSegment time model for the projection: t = unit * (phi + (1 - phi) * rows / rows0), phi = --shrink-fixed (share\\nthat does not scale with the rows: loading the weights), unit fitted on the segments done.\\n\\nEvery text goes through segment k before segment k+1 is loaded, so each weight is read once per chunk.\\nThe residual state between segments lives in one file on local disk, rewritten in place.\\nIf the disk cannot hold the state of all texts, the texts are split into chunks (each chunk reads the\\nmodel again).\\n\\n    python run_pipeline.py --bin BIN_DIR --segs \'GLOB\' --csv train.csv --out OUT_DIR --tag flash\\n        [--work /tmp/ntl] [--prefix STR] [--max-text-tokens 320] [--seq-batch 8] [--state-dtype auto]\\n        [--limit N] [--deadline-s S] [--pack] [--ubatch-div P] [--budget-s S] [--prefetch [--prefetch-after F]]\\n\\n--pack sorts the texts by token count (longest first) and packs them into padded decodes (see ntl-segrun.cpp);\\nthe scores are put back in the input order. --budget-s is a hard limit for the whole call: every ntl-segrun call\\ngets the time left as its timeout, and after each segment the time of the rest is projected from the segments\\ndone so far; if it does not fit, the call stops with exit code 3 (BudgetExceeded) and writes nothing.\\n--prefetch: once ntl-segrun has loaded segment k (\\"context ready\\"), a background thread reads segment k+1 once\\n(to /dev/null), so its pages are in the page cache when it is mapped; during the last segment it reads\\n--prefetch-after (e.g. the first segment of the next model). The same bytes, only earlier: scores are unchanged.\\n\\nWrites OUT_DIR/{tag}_scores.npz (per-token logprob/entropy/m2/rank, offsets, ids), {tag}_features.csv\\nand {tag}_timing.json.\\n\\"\\"\\"\\nimport argparse\\nimport glob\\nimport json\\nimport os\\nimport re\\nimport shutil\\nimport struct\\nimport subprocess\\nimport sys\\nimport threading\\nimport time\\n\\nimport numpy as np\\nimport pandas as pd\\n\\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\\nimport features  # noqa: E402\\nimport segio  # noqa: E402\\n\\nCHAT_PREFIX = \'[gMASK]<sop><|user|><|assistant|><think></think>\'\\n\\n\\ndef seg_index(path):\\n    m = re.search(r\'seg(\\\\d+)-of-(\\\\d+)\', os.path.basename(path))\\n    assert m, path\\n    return int(m.group(1)), int(m.group(2))\\n\\n\\ndef gguf_kv_u32(path, key):\\n    \\"\\"\\"Read one uint32 metadata value from a GGUF header without the gguf package.\\"\\"\\"\\n    with open(path, \'rb\') as f:\\n        assert f.read(4) == b\'GGUF\'\\n        _ver, _nt, nkv = struct.unpack(\'<IQQ\', f.read(20))\\n\\n        def rstr():\\n            (n,) = struct.unpack(\'<Q\', f.read(8))\\n            return f.read(n).decode(\'utf-8\', \'replace\')\\n\\n        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}\\n\\n        def skip(t):\\n            if t == 8:\\n                rstr()\\n            elif t == 9:\\n                it, n = struct.unpack(\'<IQ\', f.read(12))\\n                if it in sizes:\\n                    f.seek(sizes[it] * n, 1)\\n                else:\\n                    for _ in range(n):\\n                        skip(it)\\n            else:\\n                f.seek(sizes[t], 1)\\n\\n        for _ in range(nkv):\\n            k = rstr()\\n            (t,) = struct.unpack(\'<I\', f.read(4))\\n            if k == key:\\n                assert t == 4, (key, t)\\n                return struct.unpack(\'<I\', f.read(4))[0]\\n            skip(t)\\n    return None\\n\\n\\nclass BudgetExceeded(RuntimeError):\\n    \\"\\"\\"The time budget (--budget-s) is not enough: stop and let the caller fall back.\\"\\"\\"\\n\\n\\nclass EarlyFailure(RuntimeError):\\n    \\"\\"\\"ntl-segrun failed before writing any output (model load or context reservation, e.g. out of GPU memory).\\"\\"\\"\\n\\n\\n_PREFETCHED = {}\\n\\n\\ndef prefetch(path):\\n    \\"\\"\\"Read a file once in a daemon thread (page cache warm-up for the next mmap); each file at most once.\\"\\"\\"\\n    path = os.path.realpath(path)\\n    if path in _PREFETCHED:\\n        return\\n    info = _PREFETCHED[path] = {\'s\': None}\\n\\n    def read():\\n        t0 = time.time()\\n        with open(path, \'rb\', buffering=0) as f:\\n            try:\\n                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)\\n            except (AttributeError, OSError):\\n                pass\\n            buf = bytearray(16 << 20)\\n            while f.readinto(buf):\\n                pass\\n        info[\'s\'] = time.time() - t0\\n    threading.Thread(target=read, daemon=True).start()\\n\\n\\ndef run(cmd, log, timeout=None, on_ready=None):\\n    \\"\\"\\"Run one ntl-segrun call; on_ready() is called when it prints \\"context ready\\" (the model is loaded).\\"\\"\\"\\n    t0 = time.time()\\n    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors=\'replace\')\\n    expired = threading.Event()\\n\\n    def kill():\\n        expired.set()\\n        p.kill()\\n    timer = threading.Timer(timeout, kill) if timeout is not None else None\\n    if timer is not None:\\n        timer.daemon = True\\n        timer.start()\\n    lines = []\\n    for line in p.stdout:\\n        lines.append(line)\\n        if on_ready is not None and \'context ready\' in line:\\n            on_ready()\\n            on_ready = None\\n    p.wait()\\n    if timer is not None:\\n        timer.cancel()\\n    out = \'\'.join(lines)\\n    if expired.is_set():\\n        with open(log, \'a\') as lf:\\n            lf.write(\'$ \' + \' \'.join(cmd) + \'\\\\n\' + out + \'\\\\n[killed: timeout]\\\\n\')\\n        raise BudgetExceeded(f\'timeout after {timeout:.0f} s: {\\" \\".join(cmd)}\')\\n    with open(log, \'a\') as lf:\\n        lf.write(\'$ \' + \' \'.join(cmd) + \'\\\\n\' + out)\\n    dt = time.time() - t0\\n    if p.returncode != 0:\\n        print(\'\\\\n\'.join(out.splitlines()[-40:]), flush=True)\\n        err = EarlyFailure if \'context ready\' not in out else RuntimeError\\n        raise err(f\'failed ({p.returncode}): {\\" \\".join(cmd)}\')\\n    return dt\\n\\n\\ndef main():\\n    ap = argparse.ArgumentParser()\\n    ap.add_argument(\'--bin\', required=True)\\n    ap.add_argument(\'--segs\', required=True, help=\'glob of the segment files\')\\n    ap.add_argument(\'--csv\', required=True)\\n    ap.add_argument(\'--text-col\', default=\'text\')\\n    ap.add_argument(\'--id-col\', default=\'id\')\\n    ap.add_argument(\'--out\', required=True)\\n    ap.add_argument(\'--tag\', required=True)\\n    ap.add_argument(\'--work\', default=\'/tmp/ntl\')\\n    ap.add_argument(\'--prefix\', default=CHAT_PREFIX)\\n    ap.add_argument(\'--max-text-tokens\', type=int, default=320)\\n    ap.add_argument(\'--seq-batch\', type=int, default=8)\\n    ap.add_argument(\'--state-dtype\', default=\'auto\', help=\'auto | f32 | f16 | bf16\')\\n    ap.add_argument(\'--threads\', type=int, default=min(4, os.cpu_count() or 4))\\n    ap.add_argument(\'--limit\', type=int, default=-1)\\n    ap.add_argument(\'--disk-frac\', type=float, default=0.8, help=\'share of the free work disk the state may use\')\\n    ap.add_argument(\'--deadline-s\', type=float, default=0, help=\'stop before starting a chunk after this many seconds\')\\n    ap.add_argument(\'--pack\', action=\'store_true\', help=\'sort by length and pack padded decodes (ntl-segrun --pack)\')\\n    ap.add_argument(\'--ubatch-div\', type=int, default=1, help=\'n_ubatch = n_batch / P (pipeline parallel on 2 GPUs)\')\\n    ap.add_argument(\'--budget-s\', type=float, default=0, help=\'hard time limit of the whole call (0 = none)\')\\n    ap.add_argument(\'--prefetch\', action=\'store_true\', help=\'read the next segment while the current one computes\')\\n    ap.add_argument(\'--prefetch-after\', default=\'\', help=\'with --prefetch: file to read during the last segment\')\\n    ap.add_argument(\'--shrink-min\', type=int, default=0,\\n                    help=\'S14: on a budget overrun keep the first m >= N texts instead of stopping (0 = stop, as S13)\')\\n    ap.add_argument(\'--shrink-fixed\', type=float, default=0.5,\\n                    help=\'share of a segment time that does not scale with the rows (projection when shrinking)\')\\n    ap.add_argument(\'--user-template\', default=\'Write a single paragraph of about {n_words} words, with no title or headings.\',\\n                    help=\\"with \'{user}\' in --prefix: the user turn of each text ({n_words} = its word count)\\")\\n    a = ap.parse_args()\\n    try:\\n        main_run(a)\\n    except BudgetExceeded as e:\\n        print(f\'[{a.tag}] BUDGET EXCEEDED: {e}\', flush=True)\\n        sys.exit(3)\\n\\n\\ndef user_prefix_tokens(a, segrun, tok_model, texts, tx, tk, log):\\n    \\"\\"\\"A prefix with a user turn that depends on the text: --prefix holds \'{user}\', replaced for each text by\\n    --user-template formatted with n_words (the text\'s word count), e.g. prvsiyan\'s GLM prefix\\n    \'[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>\'.\\n    ntl-segrun tokenize takes one prefix for all texts, so the tokens are put together from two calls (exact: the\\n    special tokens split the string before BPE, so each plain-text piece is tokenized on its own):\\n      full = tokenize(texts, prefix with an empty user turn) = H + T + text   (H = up to \'{user}\', T = the rest)\\n      user = tokenize(user turns, prefix H)                    = H + U_i\\n    and each text gets H + U_i + T + text, with n_prefix = len(H + U_i + T). Checked on the first 3 texts\\n    against a tokenization with their whole prefix; if that check fails (a tokenizer where the pieces are not\\n    independent), the exact fallback tokenizes each group of texts that share the user turn with its whole prefix.\\"\\"\\"\\n    users = [a.user_template.format(n_words=len(t.split())) for t in texts]\\n    try:\\n        return _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log)\\n    except AssertionError as e:\\n        # exact fallback: one tokenize call per distinct user turn (texts with the same word count share it)\\n        print(f\'[{a.tag}] user-turn prefix: piecewise tokens rejected ({e}); tokenizing by groups\', flush=True)\\n    groups = {}\\n    for i, u in enumerate(users):\\n        groups.setdefault(u, []).append(i)\\n    seqs = [None] * len(texts)\\n    for j, (u, idx) in enumerate(groups.items()):\\n        gx, gk = tk + f\'.g{j}.bin\', tk + f\'.g{j}_tok.bin\'\\n        segio.write_texts(gx, [texts[i] for i in idx])\\n        run([segrun, \'tokenize\', \'--model\', tok_model, \'--texts\', gx, \'--out\', gk, \'--prefix\', a.prefix.replace(\'{user}\', u),\\n             \'--max-text-tokens\', str(a.max_text_tokens)], log)\\n        for i, sq in zip(idx, segio.read_tokens(gk)):\\n            seqs[i] = sq\\n        os.remove(gx); os.remove(gk)\\n    print(f\'[{a.tag}] user-turn prefix: {len(groups)} groups, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} \'\\n          f\'tokens; e.g. {users[0]!r}\', flush=True)\\n    return seqs\\n\\n\\ndef _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log):\\n    head = a.prefix.split(\'{user}\')[0]\\n    run([segrun, \'tokenize\', \'--model\', tok_model, \'--texts\', tx, \'--out\', tk, \'--prefix\', a.prefix.replace(\'{user}\', \'\'),\\n         \'--max-text-tokens\', str(a.max_text_tokens)], log)\\n    full = segio.read_tokens(tk)\\n    ux, uk = tk + \'.user_texts.bin\', tk + \'.user_tok.bin\'\\n    segio.write_texts(ux, users)\\n    run([segrun, \'tokenize\', \'--model\', tok_model, \'--texts\', ux, \'--out\', uk, \'--prefix\', head,\\n         \'--max-text-tokens\', \'100000\'], log)\\n    user = segio.read_tokens(uk)\\n    n_h = user[0][1]\\n    seqs = []\\n    for (f_ids, f_pre), (u_ids, u_pre) in zip(full, user):\\n        assert u_pre == n_h and f_pre >= n_h and list(f_ids[:n_h]) == list(u_ids[:n_h]), \'prefix head differs\'\\n        seqs.append((np.concatenate([u_ids, f_ids[n_h:]]).astype(\'<i4\'), len(u_ids) + f_pre - n_h))\\n    for i in range(min(3, len(texts))):\\n        one_x, one_k = tk + f\'.check{i}.bin\', tk + f\'.check{i}_tok.bin\'\\n        segio.write_texts(one_x, [texts[i]])\\n        run([segrun, \'tokenize\', \'--model\', tok_model, \'--texts\', one_x, \'--out\', one_k,\\n             \'--prefix\', a.prefix.replace(\'{user}\', users[i]), \'--max-text-tokens\', str(a.max_text_tokens)], log)\\n        ids, pre = segio.read_tokens(one_k)[0]\\n        assert pre == seqs[i][1] and list(ids) == list(seqs[i][0]), f\'user-prefix tokens differ for text {i}\'\\n    print(f\'[{a.tag}] user-turn prefix: head {n_h} tokens, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} \'\\n          f\'tokens (pieces checked on {min(3, len(texts))} texts); e.g. {users[0]!r}\', flush=True)\\n    return seqs\\n\\n\\ndef project_rest(a, seg_t, seg_rows, rows0, rows_kept, rest):\\n    \\"\\"\\"Projected time of the `rest` segments (the last counted double, as in the S13 projection) if only the first\\n    m texts are kept, for every m (array, increasing). Per-segment time t = unit * (phi + (1 - phi) * rows / rows0),\\n    unit = mean over the segments done (each normalised by the rows it ran with).\\"\\"\\"\\n    phi = a.shrink_fixed\\n    unit = float(np.mean([t / (phi + (1 - phi) * r / rows0) for t, r in zip(seg_t, seg_rows)]))\\n    return unit * (phi + (1 - phi) * np.cumsum(rows_kept) / rows0) * (rest + (1 if rest > 0 else 0))\\n\\n\\ndef main_run(a):\\n\\n    t_start = time.time()\\n\\n    def left():\\n        return None if not a.budget_s else a.budget_s - (time.time() - t_start)\\n\\n    os.makedirs(a.out, exist_ok=True)\\n    os.makedirs(a.work, exist_ok=True)\\n    log = os.path.join(a.out, f\'{a.tag}_run.log\')\\n    segrun = os.path.join(a.bin, \'ntl-segrun\')\\n\\n    segs = sorted(glob.glob(a.segs), key=lambda p: seg_index(p)[0])\\n    assert segs, a.segs\\n    n_seg = seg_index(segs[0])[1]\\n    assert [seg_index(p)[0] for p in segs] == list(range(n_seg)), segs\\n    ranges = [(gguf_kv_u32(p, \'ntl.layer_start\'), gguf_kv_u32(p, \'ntl.layer_end\')) for p in segs]\\n    print(f\'[{a.tag}] {n_seg} segments, layers {ranges}\', flush=True)\\n    for (s0, e0), (s1, _e1) in zip(ranges, ranges[1:]):\\n        assert e0 == s1, ranges\\n\\n    df = pd.read_csv(a.csv)\\n    if a.limit > 0:\\n        df = df.iloc[:a.limit]\\n    texts = df[a.text_col].astype(str).tolist()\\n    tx = os.path.join(a.work, f\'{a.tag}_texts.bin\')\\n    tk = os.path.join(a.work, f\'{a.tag}_tok.bin\')\\n    segio.write_texts(tx, texts)\\n    if \'{user}\' in a.prefix:\\n        seqs = user_prefix_tokens(a, segrun, segs[0], texts, tx, tk, log)\\n    else:\\n        run([segrun, \'tokenize\', \'--model\', segs[0], \'--texts\', tx, \'--out\', tk, \'--prefix\', a.prefix,\\n             \'--max-text-tokens\', str(a.max_text_tokens)], log)\\n        seqs = segio.read_tokens(tk)\\n    n_rows = np.array([len(ids) for ids, _ in seqs])\\n    # processing order: longest first when packing (similar lengths share a decode, little padding)\\n    order = np.argsort(-n_rows, kind=\'stable\') if a.pack else np.arange(len(seqs))\\n    print(f\'[{a.tag}] {len(seqs)} texts, {n_rows.sum()} rows, max {n_rows.max()}, prefix {seqs[0][1]}\', flush=True)\\n\\n    # state width: glm5-next hc*n_embd, glm-dsa n_embd (read from the first segment\'s metadata)\\n    n_embd = gguf_kv_u32(segs[0], \'glm5-next.embedding_length\')\\n    if n_embd is not None:\\n        width = gguf_kv_u32(segs[0], \'glm5-next.hyper_connection.count\') * n_embd\\n    else:\\n        width = gguf_kv_u32(segs[0], \'glm-dsa.embedding_length\')\\n    free = shutil.disk_usage(a.work).free\\n    if a.state_dtype == \'auto\':\\n        # exact f32 if the whole state fits in one chunk, else bf16 (half the disk, no overflow risk)\\n        a.state_dtype = \'f32\' if n_rows.sum() * width * 4 <= free * a.disk_frac else \'bf16\'\\n        print(f\'[{a.tag}] state dtype auto -> {a.state_dtype}\', flush=True)\\n    el = 2 if a.state_dtype in (\'f16\', \'bf16\') else 4\\n    max_rows = int(free * a.disk_frac / (width * el))\\n    chunks, cur, cur_rows = [], [], 0\\n    for i in order:\\n        r = n_rows[i]\\n        if cur and cur_rows + r > max_rows:\\n            chunks.append(cur)\\n            cur, cur_rows = [], 0\\n        cur.append(i)\\n        cur_rows += r\\n    chunks.append(cur)\\n    print(f\'[{a.tag}] state width {width}, {el} B/value, {free/2**30:.1f} GiB free on {a.work} -> \'\\n          f\'{len(chunks)} chunk(s)\', flush=True)\\n\\n    multi_gpu = False\\n    try:\\n        out = subprocess.run([\'nvidia-smi\', \'-L\'], capture_output=True, text=True).stdout\\n        multi_gpu = out.count(\'GPU \') > 1\\n    except FileNotFoundError:\\n        pass\\n\\n    timing = {\'tag\': a.tag, \'n_texts\': len(seqs), \'n_rows\': int(n_rows.sum()), \'chunks\': [], \'segments\': segs,\\n              \'ranges\': ranges, \'seq_batch\': a.seq_batch, \'state_dtype\': a.state_dtype, \'prefix\': a.prefix,\\n              \'pack\': a.pack, \'ubatch_div\': a.ubatch_div, \'budget_s\': a.budget_s}\\n    all_scores = [None] * len(seqs)\\n    st = os.path.join(a.work, f\'{a.tag}_state.bin\')\\n    done = 0\\n    can_shrink = a.shrink_min > 0 and len(chunks) == 1 and not a.pack\\n    if can_shrink:\\n        timing[\'shrinks\'] = []\\n    for ci, idx in enumerate(chunks):\\n        if a.deadline_s and time.time() - t_start > a.deadline_s:\\n            print(f\'[{a.tag}] deadline reached before chunk {ci}, stopping\', flush=True)\\n            break\\n        ctk = os.path.join(a.work, f\'{a.tag}_tok_c{ci}.bin\')\\n        segio.write_tokens(ctk, [seqs[i] for i in idx])\\n        sc = os.path.join(a.work, f\'{a.tag}_scores_c{ci}.bin\')\\n        seg_t = []\\n        rows0 = int(n_rows[idx].sum())\\n        seg_rows = []   # rows of the chunk when each segment ran (they drop after a shrink)\\n        for k, p in enumerate(segs):\\n            while True:\\n                cmd = [segrun, \'run\', \'--model\', p, \'--tokens\', ctk, \'--threads\', str(a.threads),\\n                       \'--seq-batch\', str(a.seq_batch), \'--state-dtype\', a.state_dtype]\\n                if multi_gpu:\\n                    cmd.append(\'--split-mid\')\\n                if a.pack:\\n                    cmd.append(\'--pack\')\\n                if a.ubatch_div > 1:\\n                    cmd += [\'--ubatch-div\', str(a.ubatch_div)]\\n                if k > 0:\\n                    cmd += [\'--state-in\', st]\\n                cmd += [\'--out\', sc if k == n_seg - 1 else st]\\n                if left() is not None and left() <= 0:\\n                    raise BudgetExceeded(\'no time left\')\\n                nxt = (segs[k + 1] if k + 1 < n_seg else segs[0] if ci + 1 < len(chunks) else a.prefetch_after)\\n                ready = (lambda f=nxt: prefetch(f)) if a.prefetch and nxt else None\\n                try:\\n                    dt = run(cmd, log, timeout=left(), on_ready=ready)\\n                    break\\n                except EarlyFailure:\\n                    # nothing written yet (the input state is intact): retry with half the texts per decode\\n                    if a.seq_batch == 1:\\n                        raise\\n                    a.seq_batch //= 2\\n                    timing[\'seq_batch_reduced_to\'] = a.seq_batch\\n                    print(f\'[{a.tag}] segment {k+1} failed before writing: retrying with seq-batch {a.seq_batch}\', flush=True)\\n            seg_t.append(dt)\\n            seg_rows.append(int(n_rows[idx].sum()))\\n            print(f\'[{a.tag}] chunk {ci+1}/{len(chunks)} segment {k+1}/{n_seg} {os.path.basename(p)}: {dt:.0f} s \'\\n                  f\'(total {time.time()-t_start:.0f} s)\', flush=True)\\n            if a.budget_s:\\n                # projection: the remaining segments of this chunk at the mean so far (the last one, with the\\n                # softmax over the vocabulary, counts double), plus the other chunks at this chunk\'s pace\\n                rest = n_seg - k - 1\\n                per = float(np.mean(seg_t))\\n                proj = per * (rest + (1 if rest > 0 else 0)) + per * n_seg * 1.15 * (len(chunks) - ci - 1)\\n                if can_shrink:   # one chunk: the same projection, aware of the rows left after a shrink\\n                    proj_m_all = project_rest(a, seg_t, seg_rows, rows0, n_rows[idx], rest)\\n                    proj = float(proj_m_all[-1])\\n                if proj > left():\\n                    if not can_shrink:\\n                        raise BudgetExceeded(f\'projected {proj:.0f} s for the rest, {left():.0f} s left\')\\n                    m = int((proj_m_all <= 0.9 * left()).sum())   # increasing in m: the count is the largest prefix\\n                    proj_m = float(proj_m_all[m - 1]) if m else float(\'inf\')\\n                    if m < a.shrink_min:\\n                        raise BudgetExceeded(f\'projected {proj:.0f} s for the rest, {left():.0f} s left; \'\\n                                             f\'not even {a.shrink_min} texts fit\')\\n                    timing[\'shrinks\'].append({\'after_segment\': k + 1, \'from\': len(idx), \'to\': m,\\n                                              \'left_s\': round(left()), \'proj_all_s\': round(proj),\\n                                              \'proj_kept_s\': round(proj_m)})\\n                    print(f\'[{a.tag}] SHRINK after segment {k+1}/{n_seg}: {len(idx)} -> {m} texts \'\\n                          f\'(rest projected {proj:.0f} s with all, {proj_m:.0f} s with {m}; {left():.0f} s left)\',\\n                          flush=True)\\n                    idx = idx[:m]\\n                    segio.write_tokens(ctk, [seqs[i] for i in idx])\\n        for i, s in zip(idx, segio.read_scores(sc)):\\n            all_scores[i] = s\\n        done += len(idx)\\n        timing[\'chunks\'].append({\'n_texts\': len(idx), \'seg_seconds\': seg_t})\\n        for f in (ctk, sc, st):\\n            if os.path.exists(f):\\n                os.remove(f)\\n\\n    ok = [i for i, s in enumerate(all_scores) if s is not None]\\n    off = np.zeros(len(ok) + 1, dtype=np.int64)\\n    off[1:] = np.cumsum([len(all_scores[i]) for i in ok])\\n    np.savez_compressed(os.path.join(a.out, f\'{a.tag}_scores.npz\'),\\n                        ids=df[a.id_col].astype(str).values[ok],\\n                        scores=np.concatenate([all_scores[i] for i in ok]).astype(np.float32),\\n                        offsets=off,\\n                        n_prefix=np.array([seqs[i][1] for i in ok]),\\n                        tokens=np.concatenate([seqs[i][0][seqs[i][1]:] for i in ok]).astype(np.int32))\\n    feats = features.text_features([all_scores[i] for i in ok], [texts[i] for i in ok])\\n    feats.insert(0, a.id_col, df[a.id_col].astype(str).values[ok])\\n    feats.to_csv(os.path.join(a.out, f\'{a.tag}_features.csv\'), index=False)\\n    timing[\'total_s\'] = time.time() - t_start\\n    if a.prefetch:\\n        timing[\'prefetch_s\'] = {os.path.basename(k): v[\'s\'] for k, v in _PREFETCHED.items()}\\n    timing[\'n_done\'] = len(ok)\\n    with open(os.path.join(a.out, f\'{a.tag}_timing.json\'), \'w\') as f:\\n        json.dump(timing, f, indent=1)\\n    print(f\'[{a.tag}] done: {len(ok)}/{len(seqs)} texts in {timing[\\"total_s\\"]:.0f} s\', flush=True)\\n\\n\\nif __name__ == \'__main__\':\\n    main()\\n", "segio.py": "\\"\\"\\"Read and write the binary files of ntl-segrun (see the header of tools/ntl-segrun/ntl-segrun.cpp).\\"\\"\\"\\nimport struct\\n\\nimport numpy as np\\n\\n\\ndef write_texts(path, texts):\\n    with open(path, \'wb\') as f:\\n        f.write(b\'NTLT\')\\n        f.write(struct.pack(\'<I\', len(texts)))\\n        for t in texts:\\n            b = t.encode(\'utf-8\')\\n            f.write(struct.pack(\'<I\', len(b)))\\n            f.write(b)\\n\\n\\ndef write_tokens(path, seqs):\\n    \\"\\"\\"seqs: list of (ids, n_prefix).\\"\\"\\"\\n    with open(path, \'wb\') as f:\\n        f.write(b\'NTLK\')\\n        f.write(struct.pack(\'<I\', len(seqs)))\\n        for ids, n_prefix in seqs:\\n            ids = np.asarray(ids, dtype=\'<i4\')\\n            f.write(struct.pack(\'<II\', len(ids), n_prefix))\\n            f.write(ids.tobytes())\\n\\n\\ndef read_tokens(path):\\n    out = []\\n    with open(path, \'rb\') as f:\\n        assert f.read(4) == b\'NTLK\'\\n        (n,) = struct.unpack(\'<I\', f.read(4))\\n        for _ in range(n):\\n            nt, npre = struct.unpack(\'<II\', f.read(8))\\n            ids = np.frombuffer(f.read(4 * nt), dtype=\'<i4\')\\n            out.append((ids, npre))\\n    return out\\n\\n\\ndef read_scores(path):\\n    \\"\\"\\"List of float32 arrays [n_scored, 4]: logprob, entropy, E[logp^2], rank.\\"\\"\\"\\n    out = []\\n    with open(path, \'rb\') as f:\\n        assert f.read(4) == b\'NTLP\'\\n        n, nf = struct.unpack(\'<II\', f.read(8))\\n        for _ in range(n):\\n            (ns,) = struct.unpack(\'<I\', f.read(4))\\n            out.append(np.frombuffer(f.read(4 * ns * nf), dtype=\'<f4\').reshape(ns, nf))\\n    return out\\n\\n\\ndef read_state(path):\\n    with open(path, \'rb\') as f:\\n        assert f.read(4) == b\'NTLS\'\\n        dt, w, nt, nr = struct.unpack(\'<IIIQ\', f.read(20))\\n        dtype = {0: \'<f4\', 1: \'<f2\'}.get(dt)\\n        if dtype is None:  # bf16\\n            raw = np.frombuffer(f.read(2 * w * nr), dtype=\'<u2\').astype(\'<u4\') << 16\\n            return raw.view(\'<f4\').reshape(nr, w)\\n        return np.frombuffer(f.read(np.dtype(dtype).itemsize * w * nr), dtype=dtype).reshape(nr, w).astype(\'f4\')\\n", "features.py": "\\"\\"\\"Per-text likelihood features from the per-token scores of ntl-segrun.\\n\\nPer scored token: lp = log-prob of the true token, H = entropy of the next-token distribution,\\nm2 = E_p[logp^2] (so Var_p[logp] = m2 - H^2), rank = how many tokens beat the true one (0 = top-1).\\n\\"\\"\\"\\nimport numpy as np\\nimport pandas as pd\\n\\n\\ndef one(s, n_chars):\\n    lp, h, m2, rank = s[:, 0].astype(np.float64), s[:, 1].astype(np.float64), s[:, 2].astype(np.float64), s[:, 3]\\n    n = len(lp)\\n    var = np.maximum(m2 - h * h, 1e-9)\\n    half = max(n // 2, 1)\\n    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]) if n else np.zeros(6)\\n    return {\\n        \'n_tok\': n,\\n        \'lp_mean\': lp.mean(),\\n        \'lp_std\': lp.std(),\\n        \'lp_q05\': q[0], \'lp_q10\': q[1], \'lp_q25\': q[2], \'lp_q50\': q[3], \'lp_q75\': q[4], \'lp_q90\': q[5],\\n        \'lp_min\': lp.min(),\\n        \'ent_mean\': h.mean(),\\n        \'ent_std\': h.std(),\\n        # Fast-DetectGPT analytic curvature: how far the text\'s log-likelihood sits above the model\'s own expectation\\n        \'fdg\': (lp + h).sum() / np.sqrt(var.sum()),\\n        \'surprise_mean\': (-lp - h).mean(),          # observed surprisal minus expected surprisal\\n        \'z_mean\': ((lp + h) / np.sqrt(var)).mean(),\\n        \'logrank_mean\': np.log1p(rank).mean(),\\n        \'top1\': (rank == 0).mean(),\\n        \'top5\': (rank < 5).mean(),\\n        \'top20\': (rank < 20).mean(),\\n        \'rank_ge100\': (rank >= 100).mean(),\\n        \'lp_mean_first\': lp[:half].mean(),\\n        \'lp_mean_second\': lp[half:].mean() if n > half else lp.mean(),\\n        \'bpc\': -lp.sum() / max(n_chars, 1) / np.log(2),\\n        \'tok_per_char\': n / max(n_chars, 1),\\n    }\\n\\n\\ndef text_features(scores, texts):\\n    return pd.DataFrame([one(s, len(t)) for s, t in zip(scores, texts)])\\n"}'

PREFIX = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>"
USER_TEMPLATE = "Write a single paragraph of about {n_words} words, with no title or headings."
NTL_SEGRUN_SHA256 = "a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0"
GEMFLASH_LABELS = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
CLAUDE5_LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]


def remaining_s() -> float:
    return MAX_RUNTIME_S - (time.time() - RUN_START)


def locate_file(filename: str) -> Path:
    matches = sorted(INPUT_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing {filename} under {INPUT_ROOT}")
    return matches[0]


def locate_model_root_with_oof(oof_filename: str, required_subpath: str = "fold_0") -> tuple[Path, Path]:
    matches = sorted(INPUT_ROOT.rglob(oof_filename))
    for p in matches:
        if (p.parent / required_subpath).exists():
            return p, p.parent
    raise FileNotFoundError(f"Could not locate {oof_filename} alongside {required_subpath} under {INPUT_ROOT}; found={matches}")


def locate_base_model_dir(*keywords: str, exclude_keywords: tuple[str, ...] = ()) -> Path:
    for p in sorted(INPUT_ROOT.rglob("config.json")):
        s = str(p).lower()
        if "fold_" in s or (p.parent / "adapter_config.json").exists():
            continue
        if all(kw.lower() in s for kw in keywords) and not any(ex.lower() in s for ex in exclude_keywords):
            return p.parent
    raise FileNotFoundError(f"Could not locate base model config.json matching {keywords} (exclude={exclude_keywords}) under {INPUT_ROOT}")


def locate_bicl_ckpt_dir(keyword: str) -> Path | None:
    for p in sorted(INPUT_ROOT.rglob("heads.safetensors")):
        s = str(p).lower()
        if keyword.lower() in s and (p.parent / "meta.json").exists() and (p.parent / "adapter" / "adapter_model.safetensors").exists():
            return p.parent
    return None


def locate_qwen27b_assets() -> tuple[Path, Path, list[Path], Path] | None:
    """Locate (adapter_dir, reference_dir, shard_paths[4], wheels_assets_root) for Qwen3.8-27B NF4."""
    adapter_matches = [
        p.parent
        for p in sorted(INPUT_ROOT.rglob("adapter_config.json"))
        if "e162_adapter" in str(p).lower() and (p.parent / "adapter_model.safetensors").exists()
    ]
    ref_matches = [
        p.parent
        for p in sorted(INPUT_ROOT.rglob("config.json"))
        if "qwen38-27b-nf4" in str(p).lower() and "adapter" not in str(p).lower()
    ]
    shard_paths: list[Path] = []
    for idx in range(1, 5):
        sm = sorted(INPUT_ROOT.rglob(f"model-{idx:05d}-of-00004.safetensors"))
        sm = [p for p in sm if "27b" in str(p).lower() or "nf4" in str(p).lower()] or sm
        if sm:
            shard_paths.append(sm[0])
    wheel_dirs = sorted(INPUT_ROOT.rglob("qwen38-offline-linux"))
    if not adapter_matches or not ref_matches or len(shard_paths) != 4 or not wheel_dirs:
        return None
    # wheel_dirs[0] is <assets_root>/name-that-llm-artifacts/qwen38-offline-linux
    wheels_root = wheel_dirs[0].parent.parent
    return adapter_matches[0], ref_matches[0], shard_paths, wheels_root


def read_ckpt_temp(ckpt_dir: Path, default: float = 1.0) -> float:
    try:
        meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
        for key in ("temp", "temperature", "T"):
            if key in meta and isinstance(meta[key], (int, float)) and float(meta[key]) > 0.05:
                return float(meta[key])
    except Exception:
        pass
    return float(default)


def ensure_bitsandbytes() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except ImportError:
        wheels = sorted(glob.glob(f"{INPUT_ROOT}/**/bitsandbytes-*.whl", recursive=True))
        if wheels:
            print(f"[Phase 15] Installing offline bitsandbytes from {wheels[0]}", flush=True)
            res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", wheels[0]])
            if res.returncode == 0:
                return True
        return False


def run_isolated_branch(
    branch: str,
    test_path: Path,
    model_root: Path,
    base_model_path: Path | None = None,
    tag_name: str | None = None,
    max_length: int = 384,
    batch_size: int = 16,
    load_in_4bit: bool = False,
) -> np.ndarray:
    stem = tag_name or branch
    out_npy = TMP_DIR / f"{stem}_test.npy"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    cmd = [
        sys.executable, "-m", "src.inference.run_branch",
        "--branch", branch,
        "--test-path", str(test_path),
        "--model-root", str(model_root),
        "--out-npy", str(out_npy),
        "--max-length", str(max_length),
        "--batch-size", str(batch_size),
    ]
    if base_model_path is not None:
        cmd.extend(["--base-model-path", str(base_model_path)])
    if load_in_4bit:
        cmd.append("--load-in-4bit")
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
    return np.load(out_npy)


def run_isolated_bicluster(
    name: str,
    query_csv: Path,
    groups_npy: Path,
    model_path: Path,
    ckpt_dir: Path,
    temp: float,
    quant_4bit: bool = False,
    target_labels: list[str] | None = None,
    pack_tokens: int = 0,
) -> dict[str, np.ndarray]:
    out_npz = TMP_DIR / f"bicl_{name}.npz"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    cmd = [
        sys.executable, "-m", "src.inference.run_bicluster",
        "--name", name,
        "--query-csv", str(query_csv),
        "--groups-npy", str(groups_npy),
        "--model-path", str(model_path),
        "--ckpt-dir", str(ckpt_dir),
        "--out-npz", str(out_npz),
        "--temp", str(temp),
    ]
    if quant_4bit:
        cmd.append("--quant-4bit")
    if pack_tokens > 0:
        cmd.extend(["--pack-tokens", str(pack_tokens)])
    if target_labels:
        cmd.extend(["--target-labels", ",".join(target_labels)])
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
    z = np.load(out_npz, allow_pickle=False)
    return {
        "plain": z["plain"].astype(np.float64),
        "cent": z["cent"].astype(np.float64),
        "multi": z["multi"].astype(bool),
        "seconds": float(z["seconds"][0]),
    }


def run_isolated_qwen27b_nf4(
    query_csv: Path,
    adapter_dir: Path,
    reference_dir: Path,
    shard_paths: list[Path],
    wheels_root: Path,
    batch_size: int = 8,
    temp: float = 1.0,
) -> dict[str, np.ndarray]:
    out_npz = TMP_DIR / "qwen27b_nf4_e162.npz"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    cmd = [
        sys.executable, "-m", "src.inference.run_qwen27b_nf4",
        "--query-csv", str(query_csv),
        "--out-npz", str(out_npz),
        "--adapter-dir", str(adapter_dir),
        "--reference", str(reference_dir),
        "--wheels-assets", str(wheels_root),
        "--config-path", str(repo_dir / "configs" / "competition.yaml"),
        "--batch-size", str(batch_size),
        "--temp", str(temp),
        "--work", str(TEMP_BASE / "r27_work"),
    ]
    for sp in shard_paths:
        cmd.extend(["--shard", str(sp)])
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
    z = np.load(out_npz, allow_pickle=False)
    return {
        "probs": z["probs"].astype(np.float64),
        "logits": z["logits"].astype(np.float64),
        "seconds": float(z["seconds"][0]),
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _symlink_segs(pattern: str, expected_n: int, name: str) -> Path:
    seen: dict[str, str] = {}
    for p in sorted(glob.glob(f"{INPUT_ROOT}/**/{pattern}", recursive=True)):
        seen.setdefault(os.path.basename(p), p)
    if len(seen) != expected_n:
        raise FileNotFoundError(f"Expected {expected_n} segments for {name}, found {len(seen)}")
    d = SEGRUN_DIR / f"segs-{name}"
    d.mkdir(parents=True, exist_ok=True)
    for b, p in seen.items():
        dst = d / b
        if not dst.exists():
            dst.symlink_to(p)
    return d


def run_glm_streaming_stage_95feat(
    test_df: pd.DataFrame,
    stage1_probs: np.ndarray,
    folds_df: pd.DataFrame,
    y_all: np.ndarray,
    labels: list[str],
    top_frac: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Stage 2A Streaming GLM-5.3 & Flash with matched 95-feat IQ3XXS (max_text_tokens=384, OOF k=2 0.2598)."""
    feat_train_path = locate_file("features_384.csv")
    train_feat_df = pd.read_csv(feat_train_path)
    base_cols = [c for c in train_feat_df.columns if c != "id"]
    aligned_train = folds_df[["id"]].merge(train_feat_df, on="id", how="left")
    if aligned_train[base_cols].isna().any().any():
        raise ValueError("Missing GLM training features after aligning to folds_df")
    x_train_59, _ = add_glm_delta_features(aligned_train, base_cols=base_cols)

    use_95 = False
    pair_cols: list[str] = []
    try:
        tr_flash_npz = locate_file("glm53flash_prefix_scores.npz")
        tr_glm_npz = locate_file("glm53_prefix_scores.npz")
        tr_pair_df = extract_paired_token_features(str(tr_flash_npz), str(tr_glm_npz))
        pair_cols = [c for c in tr_pair_df.columns if c != "id"]
        aligned_pair = folds_df[["id"]].merge(tr_pair_df, on="id", how="left")
        if not aligned_pair[pair_cols].isna().any().any():
            x_train_glm = np.hstack([x_train_59, aligned_pair[pair_cols].to_numpy(dtype=np.float64)])
            use_95 = True
        else:
            x_train_glm = x_train_59
    except Exception as exc:
        print(f"[Phase 15 GLM] Paired train npz fallback to 59-feat: {exc}", flush=True)
        x_train_glm = x_train_59

    routed_order = select_glm_priority_indices(stage1_probs, labels, top_frac=top_frac)
    if len(routed_order) == 0:
        return np.zeros_like(stage1_probs), np.zeros(len(test_df), dtype=bool)
    print(f"[Phase 15 GLM Route] Selected {len(routed_order)}/{len(test_df)} priority rows (95feat={use_95})", flush=True)

    code_dir = SEGRUN_DIR / "code"
    out_dir = SEGRUN_DIR / "out"
    state_dir = SEGRUN_DIR / "state"
    bin_dir = SEGRUN_DIR / "bin"
    for d in (code_dir, out_dir, state_dir, bin_dir):
        d.mkdir(parents=True, exist_ok=True)
    for fname, content in json.loads(SEGRUN_FILES_JSON).items():
        (code_dir / fname).write_text(content, encoding="utf-8")

    cands = [Path(p) for p in sorted(glob.glob(f"{INPUT_ROOT}/**/ntl-bin/ntl-segrun", recursive=True))]
    ok_bins = [
        p for p in cands
        if _sha256(p) == NTL_SEGRUN_SHA256 and p.with_name("lib").joinpath("libcublasLt.so.13").exists()
    ]
    if not ok_bins:
        raise FileNotFoundError(f"Verified ntl-segrun not found among {cands}")
    bin_exe = bin_dir / "ntl-segrun"
    shutil.copy(ok_bins[0], bin_exe)
    os.chmod(bin_exe, 0o755)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{ok_bins[0].with_name('lib')}:{os.environ.get('LD_LIBRARY_PATH', '')}")

    flash_dir = _symlink_segs("flash_iq3xxs-seg*-of-06-*.gguf", 6, "flash")
    glm53_dir = _symlink_segs("glm53_iq3xxs-seg*-of-19-*.gguf", 19, "glm53")
    first_glm53 = sorted(glm53_dir.glob("*.gguf"))[0]

    query_csv = SEGRUN_DIR / "query.csv"
    routed_df = test_df.iloc[routed_order][["id", "text"]].copy()
    routed_df["text"] = routed_df["text"].fillna("").astype(str)
    routed_df.to_csv(query_csv, index=False)

    shrink_min = min(len(routed_df), 64)
    glm_deadline = MAX_RUNTIME_S - 2700.0
    for tag, seg_dir, frac, extra in (
        ("flash", flash_dir, 0.25, ["--prefetch-after", str(first_glm53)]),
        ("glm53", glm53_dir, 1.00, []),
    ):
        left = glm_deadline - (time.time() - RUN_START)
        if left < 120:
            raise TimeoutError(f"Insufficient time left before {tag}: {left:.0f}s")
        budget_s = int(left * frac) if frac < 1.0 else int(left)
        cmd = [
            sys.executable, str(code_dir / "run_pipeline.py"),
            "--bin", str(bin_dir), "--segs", str(seg_dir / "*.gguf"),
            "--csv", str(query_csv), "--out", str(out_dir),
            "--tag", tag, "--work", str(state_dir),
            "--seq-batch", "8", "--state-dtype", "auto",
            "--max-text-tokens", "384",
            "--prefix", PREFIX, "--user-template", USER_TEMPLATE,
            "--prefetch", "--budget-s", str(budget_s), "--shrink-min", str(shrink_min),
            *extra,
        ]
        t0 = time.time()
        res = subprocess.run(cmd, env=env)
        print(f"[Phase 15 GLM {tag}] rc={res.returncode} took={time.time() - t0:.1f}s (budget={budget_s}s)", flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"run_pipeline {tag} exited with {res.returncode}")

    flash_df = pd.read_csv(out_dir / "flash_features.csv").rename(
        columns={c: f"flash:{c}" for c in pd.read_csv(out_dir / "flash_features.csv", nrows=0).columns if c != "id"}
    )
    glm53_df = pd.read_csv(out_dir / "glm53_features.csv").rename(
        columns={c: f"glm53:{c}" for c in pd.read_csv(out_dir / "glm53_features.csv", nrows=0).columns if c != "id"}
    )
    scored_df = flash_df.merge(glm53_df, on="id", how="inner")
    if scored_df.empty:
        return np.zeros_like(stage1_probs), np.zeros(len(test_df), dtype=bool)

    x_test_59, _ = add_glm_delta_features(scored_df, base_cols=base_cols)
    if use_95 and (out_dir / "flash_scores.npz").exists() and (out_dir / "glm53_scores.npz").exists():
        te_pair_df = extract_paired_token_features(str(out_dir / "flash_scores.npz"), str(out_dir / "glm53_scores.npz"))
        te_merged = scored_df[["id"]].merge(te_pair_df, on="id", how="left")
        x_test_scored = np.hstack([x_test_59, te_merged[pair_cols].to_numpy(dtype=np.float64)])
        c_reg = 0.05
    else:
        x_test_scored = x_test_59
        x_train_glm = x_train_59
        c_reg = 0.10

    oof_glm, test_glm_scored = fit_predict_glm_hybrid_cv(
        features=x_train_glm,
        y_all=y_all,
        folds=folds_df["fold"].to_numpy(),
        test_features=x_test_scored,
        C=c_reg,
        lr_weight=0.65,
    )
    k2_glm, _ = evaluate_oof_simulated_test(y_all, folds_df["prompt_id"].to_numpy(), oof_glm, k=2, n_seeds=100)
    print(f"[Phase 15 GLM-Hybrid-{x_train_glm.shape[1]}feat CV] OOF k=2: {k2_glm:.4f} | scored: {len(scored_df)}/{len(test_df)}", flush=True)

    id_to_row = {str(rid): i for i, rid in enumerate(test_df["id"].tolist())}
    test_glm_full = np.zeros_like(stage1_probs)
    actual_mask = np.zeros(len(test_df), dtype=bool)
    for j, rid in enumerate(scored_df["id"].tolist()):
        row_idx = id_to_row.get(str(rid))
        if row_idx is not None:
            test_glm_full[row_idx] = test_glm_scored[j]
            actual_mask[row_idx] = True
    return test_glm_full, actual_mask


def build_stratified_canary(folds_df: pd.DataFrame, labels: list[str], per_class: int = 1) -> pd.DataFrame:
    parts = []
    for lbl in labels:
        sub = folds_df[folds_df["model"] == lbl]
        if len(sub) > 0:
            parts.append(sub.iloc[:per_class][["id", "text", "model"]])
    return pd.concat(parts, axis=0, ignore_index=True)


def run_atlas_low_margin_stage(
    test_df: pd.DataFrame,
    current_probs: np.ndarray,
    base_model_path: Path,
    labels: list[str],
    canary_df: pd.DataFrame,
    margin_thresh: float = 0.30,
    max_rows: int = 1000,
    atlas_weight: float = 0.10,
) -> np.ndarray:
    left = remaining_s()
    if left < 900.0:
        print(f"[Phase 15 ATLAS] Skipped: insufficient time left ({left:.0f}s)", flush=True)
        return current_probs

    atlas_bundle = locate_file("atlas_bundle.json")
    atlas_root = atlas_bundle.parent
    atlas_meta = json.loads(atlas_bundle.read_text(encoding="utf-8"))
    atlas_src_labels = atlas_meta["labels"]

    part = np.sort(current_probs, axis=1)
    margins = part[:, -1] - part[:, -2]
    cand_idx = np.where(margins < margin_thresh)[0]
    if len(cand_idx) == 0:
        cand_idx = np.argsort(margins)[: min(1, len(test_df))]
    if len(cand_idx) > max_rows:
        cand_idx = cand_idx[np.argsort(margins[cand_idx])[:max_rows]]

    n_canary = len(canary_df)
    all_texts = (
        canary_df["text"].fillna("").astype(str).tolist()
        + test_df.iloc[cand_idx]["text"].fillna("").astype(str).tolist()
    )
    print(f"[Phase 15 ATLAS] Routing {len(cand_idx)}/{len(test_df)} low-margin rows + {n_canary} canary rows (left={left:.0f}s)", flush=True)
    texts_json = TMP_DIR / "atlas_texts.json"
    out_npy = TMP_DIR / "atlas_probs.npy"
    texts_json.write_text(json.dumps(all_texts), encoding="utf-8")

    runner = "\n".join([
        "import json, sys, numpy as np",
        f"sys.path.insert(0, {str(atlas_root)!r})",
        "from ntl_atlas.inference import predict",
        f"texts = json.loads(open({str(texts_json)!r}, encoding='utf-8').read())",
        f"probs = predict(texts, base_path={str(base_model_path)!r}, bundle_path={str(atlas_root)!r}, batch_size=1)",
        f"np.save({str(out_npy)!r}, probs)",
    ])
    t0 = time.time()
    subprocess.run([sys.executable, "-c", runner], check=True, timeout=max(300, int(left - 300)))
    atlas_raw = np.load(out_npy)
    atlas_aligned = align_probs_to_labels(atlas_raw, atlas_src_labels, labels)
    canary_acc = verify_canary_alignment(
        atlas_aligned[:n_canary], canary_df["model"].tolist(), labels, min_acc=0.30, name="atlas_qwen3_8b",
    )
    atlas_p = atlas_aligned[n_canary:]
    print(f"[Phase 15 ATLAS] Aligned {atlas_p.shape} | canary_acc={canary_acc:.4f} ({n_canary} rows) | took={time.time() - t0:.1f}s", flush=True)

    out = current_probs.copy()
    out[cand_idx] = blend_log_probs([current_probs[cand_idx], atlas_p], np.array([1.0 - atlas_weight, atlas_weight]))
    return out


def cluster_gated_bicluster_mix(
    own_probs: np.ndarray,
    bicl_results: list[tuple[str, float, np.ndarray, np.ndarray]],
    share_multi: float = 0.65,
    share_single: float = 0.45,
) -> tuple[np.ndarray, int]:
    """Mix Bi-Cluster log-probs with row-wise share gated by whether the row belongs to a cluster>=2."""
    wsum = sum(w for _, w, _, _ in bicl_results)
    lpc = sum((w / wsum) * lp for _, w, lp, _ in bicl_results)
    multi_any = np.zeros(len(own_probs), dtype=bool)
    for _, _, _, m in bicl_results:
        multi_any |= m
    row_share = np.where(multi_any, share_multi, share_single)[:, None]
    log_own = np.log(np.clip(own_probs, 1e-15, 1.0))
    mixed = softmax((1.0 - row_share) * log_own + row_share * lpc, axis=1)
    changed = int((mixed.argmax(1) != own_probs.argmax(1)).sum())
    return mixed, changed


def main() -> None:
    cfg = load_config(repo_dir / "configs" / "competition.yaml")
    labels = cfg["labels"]
    label_to_lab = get_label_to_lab(cfg)
    label_to_idx = {l: i for i, l in enumerate(labels)}

    has_bnb = ensure_bitsandbytes()
    test_path = locate_file("test.csv")
    folds_path = locate_file("folds_5_sgkf.parquet")
    test_df = pd.read_csv(test_path)
    folds_df = pd.read_parquet(folds_path)
    y_all = folds_df["model"].map(label_to_idx).to_numpy()
    pids = folds_df["prompt_id"].to_numpy()
    folds_arr = folds_df["fold"].to_numpy()
    test_texts = test_df["text"].fillna("").astype(str).tolist()

    oof_deb_path, deb_root = locate_model_root_with_oof("oof_desklib-deberta-v3-large.npy", "fold_0")
    oof_mod_path, mod_root = locate_model_root_with_oof("oof_modernbert-large.npy", "fold_0")
    oof_emb8_path, emb8_root = locate_model_root_with_oof("oof_qwen3_emb_8b_482k_wpca_linear.npy", "fold_0")

    qwen8_base_dir = locate_base_model_dir("qwen-3", "8b-base", exclude_keywords=("embedding",))
    qwen14_base_dir = locate_base_model_dir("qwen-3", "14b-base", exclude_keywords=("embedding",))
    qwen_emb8_base_dir = locate_base_model_dir("qwen-3-embedding", "8b")
    phi4_base_dir = locate_base_model_dir("phi-4", exclude_keywords=("cluster_", "v24", "v20"))
    mistral24_base_dir = locate_base_model_dir("mistral-small-24b", exclude_keywords=("cluster_", "v24", "v20"))
    qwen27b_assets = locate_qwen27b_assets()
    print(
        f"[Phase 15 Paths] emb8={qwen_emb8_base_dir} | phi4={phi4_base_dir} | q14={qwen14_base_dir} | "
        f"mistral24={mistral24_base_dir} | atlas={qwen8_base_dir} | qwen27b_ready={qwen27b_assets is not None}",
        flush=True,
    )

    canary_36 = build_stratified_canary(folds_df, labels, per_class=2)
    canary_18 = build_stratified_canary(folds_df, labels, per_class=1)
    canary_gemflash = build_stratified_canary(folds_df, GEMFLASH_LABELS, per_class=6)  # 18 rows (6 per Flash model)
    canary_claude5 = build_stratified_canary(folds_df, CLAUDE5_LABELS, per_class=4)    # 20 rows (4 per Claude model)
    n_c36 = len(canary_36)
    stress_text = ("This synthetic stress-test passage verifies full 512-token VRAM headroom on Kaggle 2xT4 GPUs. " * 60).strip()
    stress_df = pd.DataFrame({"id": ["_stress_0", "_stress_1"], "text": [stress_text, stress_text]})
    llm_combined_csv = TMP_DIR / "llm_canary_stress_plus_test.csv"
    pd.concat([canary_36[["id", "text"]], stress_df, test_df[["id", "text"]]], axis=0, ignore_index=True).to_csv(llm_combined_csv, index=False)

    # Stage 0: Prompt Clustering via Qwen3-Embedding-8B (thr=0.70) for Bi-Cluster readers
    tfidf_sim = tfidf_prompt_similarity(test_texts)
    g_tfidf, _ = capped_agglomerative_clustering(tfidf_sim, cap=len(labels), thr=0.15)
    g_bicl = g_tfidf
    try:
        t0 = time.time()
        e_q = run_isolated_branch("qwen3_emb_8b_groups", test_path, qwen_emb8_base_dir, tag_name="qwen3_emb_8b_groups")
        e_q32 = e_q.astype(np.float32)
        sim_q = np.clip(e_q32 @ e_q32.T, -1.0, 1.0)
        np.fill_diagonal(sim_q, 0.0)
        g_q, _ = capped_agglomerative_clustering(sim_q, cap=len(labels), thr=0.70)
        sz_q = np.bincount(g_q)[g_q]
        sz_tf = np.bincount(g_tfidf)[g_tfidf]
        frac_q = float(((sz_q >= 2) & (sz_q <= len(labels))).mean())
        frac_tf = float(((sz_tf >= 2) & (sz_tf <= len(labels))).mean())
        print(
            f"[Stage 0 Qwen3-Emb-8B Groups] clusters={len(np.unique(g_q))} (tfidf={len(np.unique(g_tfidf))}) | "
            f"in_2..18: qwen={frac_q:.3f} tfidf={frac_tf:.3f} | took={time.time() - t0:.1f}s",
            flush=True,
        )
        if len(test_df) < 20 or frac_q >= 0.05:
            g_bicl = g_q
        del e_q, e_q32, sim_q
    except Exception as exc:
        print(f"[Stage 0 Qwen3-Emb-8B Groups Fallback] Using TF-IDF groups due to: {exc}", flush=True)

    # Stage 1A: Hot-cache Qwen3-Emb-8B LoRA immediately after Stage 0 + SVC-v2 + DeBERTa-v2 + ModernBERT-v3
    test_map: dict[str, np.ndarray] = {}
    emb8_ok = False
    for mode_tag, use_4bit, bs in (("fp16", False, 4), ("4bit", has_bnb, 8)):
        if mode_tag == "4bit" and not use_4bit:
            continue
        try:
            t0 = time.time()
            p_emb8_all = run_isolated_branch(
                "qwen3_emb_8b_lora", llm_combined_csv, emb8_root, qwen_emb8_base_dir,
                tag_name=f"qwen3_emb_8b_{mode_tag}", max_length=512, batch_size=bs, load_in_4bit=use_4bit,
            )
            emb8_acc = verify_canary_alignment(
                p_emb8_all[:n_c36], canary_36["model"].tolist(), labels, min_acc=0.40, name=f"qwen3_emb_8b_{mode_tag}"
            )
            test_map["qwen3_emb_8b_lin"] = p_emb8_all[n_c36 + len(stress_df) :]
            emb8_ok = True
            print(f"[Stage 1A Qwen3-Emb-8B] Verified | canary_acc={emb8_acc:.4f} | took={time.time() - t0:.1f}s ({mode_tag})", flush=True)
            break
        except Exception as exc:
            print(f"[Stage 1A Qwen3-Emb-8B {mode_tag} failed]: {exc}", flush=True)
    if not emb8_ok:
        raise RuntimeError("Qwen3-Embedding-8B failed in both fp16 and 4bit modes")

    oof_deb = np.load(oof_deb_path)
    oof_mod = np.load(oof_mod_path)
    oof_emb8 = np.load(oof_emb8_path)

    saved_svc_matches = list(INPUT_ROOT.rglob("transformers.joblib"))
    oof_svc_matches = list(INPUT_ROOT.rglob("oof_svc_482k_v23.npy"))
    if saved_svc_matches and oof_svc_matches:
        t0 = time.time()
        oof_svc = np.load(oof_svc_matches[0])
        test_svc = predict_from_saved_openpool_svc(saved_svc_matches[0].parent, test_df)
        print(f"[Stage 1A OpenPool-SVC v2] Loaded & predicted {test_svc.shape} in {time.time() - t0:.1f}s", flush=True)
    else:
        pool_matches = list(INPUT_ROOT.rglob("clean_open_pool.parquet"))
        pool_df = pd.read_parquet(pool_matches[0]) if pool_matches else None
        oof_svc, test_svc = run_cv(
            folds_df=folds_df, test_df=test_df, labels=labels, label_to_lab=label_to_lab,
            mode="4view-svc", pool_df=pool_df, sim_k=2, sim_seeds=100,
        )
        del pool_df
        gc.collect()

    branch_names = ["svc", "deberta", "modernbert", "qwen3_emb_8b_lin"]
    oof_list = [oof_svc, oof_deb, oof_mod, oof_emb8]
    max_w = [0.12, 1.0, 1.0, 1.0]

    temps, cal_oofs = fit_per_model_temperatures_oof(oof_list, y_all, folds_arr, n_classes=len(labels))
    weights, oof_stage1 = fit_nested_logloss_weights(cal_oofs, y_all, folds_arr, max_weights=max_w, n_classes=len(labels))
    blend_k2, blend_k2_std = evaluate_oof_simulated_test(y_all, pids, oof_stage1, k=2, n_seeds=100)
    print(
        f"[Stage 1A Calibrated P15 4-Branch] branches={branch_names} | temps={np.round(temps, 3)} | "
        f"weights={np.round(weights, 4)} | OOF k=2: {blend_k2:.4f} +/- {blend_k2_std:.4f}",
        flush=True,
    )

    t0 = time.time()
    test_deb = run_isolated_branch("deberta", test_path, deb_root, max_length=512, batch_size=16)
    print(f"[Stage 1A DeBERTa-v2] Done {test_deb.shape} in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    test_mod = run_isolated_branch("modernbert", test_path, mod_root, max_length=768, batch_size=16)
    print(f"[Stage 1A ModernBERT-v3] Done {test_mod.shape} in {time.time() - t0:.1f}s", flush=True)

    test_map["svc"] = test_svc
    test_map["deberta"] = test_deb
    test_map["modernbert"] = test_mod

    active_tests = [apply_temperature(test_map[n], t) for n, t, w in zip(branch_names, temps, weights) if n in test_map and w > 1e-6]
    active_weights = np.array([float(w) for n, w in zip(branch_names, weights) if n in test_map and w > 1e-6], dtype=np.float64)
    active_weights /= active_weights.sum()
    test_stage1a = blend_log_probs(active_tests, active_weights)

    # Stage 1B: Independent ModernBERT-large encoder (nlm-enc-v5, w=0.10)
    extra_probs = [test_stage1a]
    extra_weights = [0.90]
    canary_plus_test_csv = TMP_DIR / "canary36_plus_test.csv"
    pd.concat([canary_36[["id", "text"]], test_df[["id", "text"]]], axis=0, ignore_index=True).to_csv(canary_plus_test_csv, index=False)
    try:
        head_matches = list(INPUT_ROOT.rglob("head.safetensors"))
        if head_matches:
            t0 = time.time()
            p_nlm_all = run_isolated_branch("nlm_enc", canary_plus_test_csv, head_matches[0].parent, tag_name="nlm_enc_v5", max_length=384)
            nlm_acc = verify_canary_alignment(p_nlm_all[:n_c36], canary_36["model"].tolist(), labels, min_acc=0.35, name="nlm_enc_v5")
            extra_probs.append(apply_temperature(p_nlm_all[n_c36:], 1.15))
            extra_weights.append(0.10)
            print(f"[Stage 1B nlm_enc_v5] Aligned | canary_acc={nlm_acc:.4f} | took={time.time() - t0:.1f}s (w=0.10)", flush=True)
    except Exception as exc:
        print(f"[Stage 1B nlm_enc_v5] Fallback skip: {exc}", flush=True)

    w_arr = np.array(extra_weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    test_stage1_own = blend_log_probs(extra_probs, w_arr)

    # Stage 1B+: Qwen3.8-27B NF4 e162 Reader (isolated offline wheel re-exec, w=0.35 into Stage 1 base)
    if qwen27b_assets is not None and remaining_s() >= 19000.0:
        try:
            r27_adapter, r27_ref, r27_shards, r27_wheels = qwen27b_assets
            t0 = time.time()
            res_r27 = run_isolated_qwen27b_nf4(
                query_csv=canary_plus_test_csv,
                adapter_dir=r27_adapter,
                reference_dir=r27_ref,
                shard_paths=r27_shards,
                wheels_root=r27_wheels,
                batch_size=8,
                temp=1.0,
            )
            r27_probs_all = res_r27["probs"]
            r27_acc = verify_canary_alignment(
                r27_probs_all[:n_c36], canary_36["model"].tolist(), labels, min_acc=0.45, name="qwen38_27b_nf4_e162",
            )
            r27_test_p = r27_probs_all[n_c36:]
            test_stage1_own = blend_log_probs([test_stage1_own, r27_test_p], np.array([0.65, 0.35], dtype=np.float64))
            print(
                f"[Stage 1B+ Qwen3.8-27B NF4 e162] Verified {r27_test_p.shape} | canary_acc={r27_acc:.4f} | "
                f"w=0.35 | took={time.time() - t0:.1f}s (left={remaining_s():.0f}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[Stage 1B+ Qwen3.8-27B NF4 Fallback] Skipped due to: {exc}", flush=True)
    else:
        print(
            f"[Stage 1B+ Qwen3.8-27B NF4] Skipped (assets={qwen27b_assets is not None}, left={remaining_s():.0f}s)",
            flush=True,
        )

    # Stage 1C: 3-Family Bi-Cluster Readers + Hot-Cache Gemini-Flash & Dual Claude-5 Specialists
    bicl_groups_npy = TMP_DIR / "bicl_canary_plus_test_groups.npy"
    canary_gids = -np.arange(1, n_c36 + 1, dtype=np.int32)
    np.save(bicl_groups_npy, np.concatenate([canary_gids, g_bicl.astype(np.int32)]))

    bicl_twin = 0.15
    bicl_results: list[tuple[str, float, np.ndarray, np.ndarray]] = []

    def _run_18c_bicl(b_name: str, b_model: Path, ckpt_kw: str, b_w: float, b_temp: float, b_q4: bool, min_rem: float, p_tok: int = 0) -> bool:
        if remaining_s() < min_rem:
            print(f"[Stage 1C {b_name}] Skipped: remaining={remaining_s():.0f}s < min_rem={min_rem:.0f}s", flush=True)
            return False
        if b_q4 and not has_bnb:
            print(f"[Stage 1C {b_name}] Skipped: bitsandbytes unavailable for 4-bit", flush=True)
            return False
        b_ckpt = locate_bicl_ckpt_dir(ckpt_kw)
        if b_ckpt is None:
            print(f"[Stage 1C {b_name}] Checkpoint {ckpt_kw} not found, skipping", flush=True)
            return False
        try:
            t0 = time.time()
            res = run_isolated_bicluster(
                name=b_name, query_csv=canary_plus_test_csv, groups_npy=bicl_groups_npy,
                model_path=b_model, ckpt_dir=b_ckpt, temp=b_temp, quant_4bit=b_q4, pack_tokens=p_tok,
            )
            c_probs = np.exp(res["plain"][:n_c36])
            b_acc = verify_canary_alignment(c_probs, canary_36["model"].tolist(), labels, min_acc=0.45, name=b_name)
            plain_te = res["plain"][n_c36:]
            cent_te = res["cent"][n_c36:]
            multi_te = res["multi"][n_c36:]
            lp_te = log_softmax_np(plain_te + bicl_twin * np.where(multi_te[:, None], cent_te, 0.0))
            bicl_results.append((b_name, b_w, lp_te, multi_te))
            print(
                f"[Stage 1C {b_name}] Verified {lp_te.shape} | canary_acc={b_acc:.4f} | "
                f"multi={int(multi_te.sum())}/{len(test_df)} | took={time.time() - t0:.1f}s (left={remaining_s():.0f}s)",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"[Stage 1C {b_name} Fallback] Skipped due to: {exc}", flush=True)
            return False

    # 1. Phi-4 14B (fp16)
    _run_18c_bicl("bicl_phi4", phi4_base_dir, "cluster_phi4_soup3_v22_v18r12_final", 0.1184, 0.9482, False, min_rem=14000.0)

    # Preliminary probability estimate using Stage 1 base (+ bicl_phi4) for family specialist routing
    prelim_p = test_stage1_own
    if bicl_results:
        prelim_p, _ = cluster_gated_bicluster_mix(test_stage1_own, bicl_results, share_multi=0.40, share_single=0.25)

    # 2. Hot-Cache Gemini-Flash 3-class Specialist on Phi-4 (while Phi-4 is hot in RAM!)
    gemflash_res: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    gem_ckpt = locate_bicl_ckpt_dir("cluster_gemflash_phi4_soup3_v22_v18r_final")
    if gem_ckpt is not None and remaining_s() >= 16500.0:
        try:
            gf_idxs = [label_to_idx[l] for l in GEMFLASH_LABELS]
            gf_rows = np.flatnonzero(prelim_p[:, gf_idxs].sum(axis=1) >= 0.06)
            if len(gf_rows) == 0:
                gf_rows = np.array([int(np.argmax(prelim_p[:, gf_idxs].sum(axis=1)))], dtype=np.int64)
            n_cgf = len(canary_gemflash)
            gf_csv = TMP_DIR / "bicl_gemflash_query.csv"
            gf_grp = TMP_DIR / "bicl_gemflash_groups.npy"
            pd.concat(
                [canary_gemflash[["id", "text"]], test_df.iloc[gf_rows][["id", "text"]]],
                axis=0, ignore_index=True,
            ).to_csv(gf_csv, index=False)
            np.save(gf_grp, np.concatenate([-np.arange(1, n_cgf + 1, dtype=np.int32), g_bicl[gf_rows].astype(np.int32)]))
            t0 = time.time()
            res_gf = run_isolated_bicluster(
                name="bicl_gemflash", query_csv=gf_csv, groups_npy=gf_grp,
                model_path=phi4_base_dir, ckpt_dir=gem_ckpt, temp=1.2598, quant_4bit=False,
                target_labels=GEMFLASH_LABELS,
            )
            gf_acc = verify_canary_alignment(
                np.exp(res_gf["plain"][:n_cgf]), canary_gemflash["model"].tolist(), GEMFLASH_LABELS,
                min_acc=0.45, name="bicl_gemflash_phi4",
            )
            gemflash_res = (gf_rows, res_gf["plain"][n_cgf:], res_gf["cent"][n_cgf:], res_gf["multi"][n_cgf:])
            print(
                f"[Stage 1D gemflash_phi4] Verified {len(gf_rows)}/{len(test_df)} rows | canary_acc={gf_acc:.4f} ({n_cgf} rows) | "
                f"took={time.time() - t0:.1f}s (hot-cache Phi-4, left={remaining_s():.0f}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[Stage 1D gemflash_phi4 Fallback] Skipped due to: {exc}", flush=True)

    # 3. Hot-Cache Claude-5 5-class Specialist on Phi-4 (still hot in RAM right after gemflash_phi4!)
    c5_idxs = [label_to_idx[l] for l in CLAUDE5_LABELS]
    c5_rows = np.flatnonzero(prelim_p[:, c5_idxs].sum(axis=1) >= 0.06)
    if len(c5_rows) == 0:
        c5_rows = np.array([int(np.argmax(prelim_p[:, c5_idxs].sum(axis=1)))], dtype=np.int64)
    n_cc5 = len(canary_claude5)
    c5_csv = TMP_DIR / "bicl_claude5_query.csv"
    c5_grp = TMP_DIR / "bicl_claude5_groups.npy"
    pd.concat(
        [canary_claude5[["id", "text"]], test_df.iloc[c5_rows][["id", "text"]]],
        axis=0, ignore_index=True,
    ).to_csv(c5_csv, index=False)
    np.save(c5_grp, np.concatenate([-np.arange(1, n_cc5 + 1, dtype=np.int32), g_bicl[c5_rows].astype(np.int32)]))

    claude5_preds: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    c5_phi4_ckpt = locate_bicl_ckpt_dir("cluster_claude5_phi4_v23_soup_final")
    if c5_phi4_ckpt is not None and remaining_s() >= 16500.0:
        try:
            t0 = time.time()
            c5_phi4_temp = read_ckpt_temp(c5_phi4_ckpt, default=1.0)
            res_c5p = run_isolated_bicluster(
                name="bicl_claude5_phi4", query_csv=c5_csv, groups_npy=c5_grp,
                model_path=phi4_base_dir, ckpt_dir=c5_phi4_ckpt, temp=c5_phi4_temp, quant_4bit=False,
                target_labels=CLAUDE5_LABELS,
            )
            c5p_acc = verify_canary_alignment(
                np.exp(res_c5p["plain"][:n_cc5]), canary_claude5["model"].tolist(), CLAUDE5_LABELS,
                min_acc=0.45, name="bicl_claude5_phi4",
            )
            claude5_preds.append(("claude5_phi4", res_c5p["plain"][n_cc5:], res_c5p["cent"][n_cc5:], res_c5p["multi"][n_cc5:]))
            print(
                f"[Stage 1D claude5_phi4] Verified {len(c5_rows)}/{len(test_df)} rows | temp={c5_phi4_temp:.3f} | "
                f"canary_acc={c5p_acc:.4f} ({n_cc5} rows) | took={time.time() - t0:.1f}s (hot-cache Phi-4, left={remaining_s():.0f}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[Stage 1D claude5_phi4 Fallback] Skipped due to: {exc}", flush=True)

    # 4. Qwen3-14B (fp16)
    _run_18c_bicl("bicl_q14", qwen14_base_dir, "cluster_q14_soup_v20_v18r_final", 0.1540, 1.0122, False, min_rem=14000.0)

    # 5. Hot-Cache Claude-5 5-class Specialist on Qwen3-14B (immediately after bicl_q14 while Qwen3-14B is hot in RAM!)
    c5_q14_ckpt = locate_bicl_ckpt_dir("cluster_claude5_q14_v23_soup_final")
    if c5_q14_ckpt is not None and remaining_s() >= 16500.0:
        try:
            t0 = time.time()
            c5_q14_temp = read_ckpt_temp(c5_q14_ckpt, default=1.0)
            res_c5q = run_isolated_bicluster(
                name="bicl_claude5_q14", query_csv=c5_csv, groups_npy=c5_grp,
                model_path=qwen14_base_dir, ckpt_dir=c5_q14_ckpt, temp=c5_q14_temp, quant_4bit=False,
                target_labels=CLAUDE5_LABELS,
            )
            c5q_acc = verify_canary_alignment(
                np.exp(res_c5q["plain"][:n_cc5]), canary_claude5["model"].tolist(), CLAUDE5_LABELS,
                min_acc=0.45, name="bicl_claude5_q14",
            )
            claude5_preds.append(("claude5_q14", res_c5q["plain"][n_cc5:], res_c5q["cent"][n_cc5:], res_c5q["multi"][n_cc5:]))
            print(
                f"[Stage 1D claude5_q14] Verified {len(c5_rows)}/{len(test_df)} rows | temp={c5_q14_temp:.3f} | "
                f"canary_acc={c5q_acc:.4f} ({n_cc5} rows) | took={time.time() - t0:.1f}s (hot-cache Qwen3-14B, left={remaining_s():.0f}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[Stage 1D claude5_q14 Fallback] Skipped due to: {exc}", flush=True)

    # 6. Mistral-Small-24B (4-bit NF4, strongest Bi-Cluster reader w=0.2987; guarded by min_rem=16000s so GLM never starves!)
    mistral_ok = _run_18c_bicl(
        "bicl_mistral24b", mistral24_base_dir, "cluster_mistral24b_soup_v20_v18r_final",
        0.2987, 0.9844, True, min_rem=16000.0, p_tok=2048,
    )

    if bicl_results:
        s_multi = 0.65 if mistral_ok else 0.50
        s_single = 0.45 if mistral_ok else 0.30
        test_stage1, changed = cluster_gated_bicluster_mix(
            test_stage1_own, bicl_results, share_multi=s_multi, share_single=s_single,
        )
        n_multi = int(np.logical_or.reduce([m for _, _, _, m in bicl_results]).sum())
        print(
            f"[Stage 1C 3-Family BiCluster Mix] readers={[n for n, _, _, _ in bicl_results]} "
            f"share_multi={s_multi} share_single={s_single} multi_rows={n_multi}/{len(test_df)} changed={changed}/{len(test_df)}",
            flush=True,
        )
    else:
        test_stage1 = test_stage1_own

    if gemflash_res is not None:
        gf_rows, gf_plain, gf_cent, gf_multi = gemflash_res
        test_stage1, gf_changed = apply_bicluster_family_specialist(
            test_stage1, labels, GEMFLASH_LABELS, gf_plain, gf_cent, gf_multi, gf_rows, lam=0.25, twin=bicl_twin,
        )
        print(f"[Stage 1D gemflash_phi4 Applied] lam=0.25 rows={len(gf_rows)} decisions_changed={gf_changed}", flush=True)

    if claude5_preds:
        c5_plain_avg = np.mean([p for _, p, _, _ in claude5_preds], axis=0)
        c5_cent_avg = np.mean([c for _, _, c, _ in claude5_preds], axis=0)
        c5_multi_any = np.logical_or.reduce([m for _, _, _, m in claude5_preds])
        c5_lam = 0.25 if len(claude5_preds) >= 2 else 0.18
        test_stage1, c5_changed = apply_bicluster_family_specialist(
            test_stage1, labels, CLAUDE5_LABELS, c5_plain_avg, c5_cent_avg, c5_multi_any, c5_rows, lam=c5_lam, twin=bicl_twin,
        )
        print(
            f"[Stage 1D Claude-5 Specialists Applied] models={[n for n, _, _, _ in claude5_preds]} "
            f"lam={c5_lam} rows={len(c5_rows)} decisions_changed={c5_changed}",
            flush=True,
        )

    print(f"[Phase 15 Stage 1 Complete] elapsed={time.time() - RUN_START:.1f}s left={remaining_s():.0f}s", flush=True)

    # Stage 2A: Proven Matched 95-Feature Hybrid GLM (exact IQ3XXS 384-tok parity, OOF k=2 0.2598, w=0.45, top 40%)
    try:
        test_glm_full, glm_mask = run_glm_streaming_stage_95feat(
            test_df=test_df, stage1_probs=test_stage1, folds_df=folds_df,
            y_all=y_all, labels=labels, top_frac=0.40,
        )
        if glm_mask.any():
            test_stage2a = apply_guarded_glm_fable_blend(
                stage1_probs=test_stage1, glm_probs=test_glm_full, routed_mask=glm_mask,
                labels=labels, glm_weight=0.45, fable_guard=True,
            )
        else:
            test_stage2a = test_stage1
    except Exception as exc:
        print(f"[Phase 15 GLM Fallback] Skipped due to: {exc}", flush=True)
        test_stage2a = test_stage1

    # Stage 2B: Aligned ATLAS Qwen3-8B on low-margin samples (< 0.30) with canary check
    try:
        test_stage2b = run_atlas_low_margin_stage(
            test_df=test_df, current_probs=test_stage2a, base_model_path=qwen8_base_dir,
            labels=labels, canary_df=canary_18,
            margin_thresh=0.30, max_rows=1000, atlas_weight=0.10,
        )
    except Exception as exc:
        print(f"[Phase 15 ATLAS Fallback] Skipped due to: {exc}", flush=True)
        test_stage2b = test_stage2a

    # Stage 3: Gated 51-feat Sibling Residual + Soft Typo + PROVEN TF-IDF Exact 2^18 Prompt-DP (thr=0.15, mix=0.65) + Sinkhorn
    sib_res = GatedSiblingStyleResidual(labels=labels, lab_map=cfg["lab_map"], strength=0.10, C=0.03)
    sib_res.fit(folds_df["text"].fillna("").astype(str).tolist(), y_all)

    test_final = run_tang3_postproc(
        probs_list=[test_stage2b],
        weights=np.array([1.0]),
        texts=test_texts,
        labels=labels,
        lab_map=cfg["lab_map"],
        sibling_model=sib_res,
        typo_penalty=cfg["postproc"]["soft_typography_penalty"],
        sinkhorn_alpha=0.20,
        sinkhorn_rho=0.30,
        prompt_dp_mix=0.65,
        prompt_dp_thr=0.15,
        prompt_dp_temp=1.0,
        prompt_group_ids=None,
    )

    preds = [labels[i] for i in np.argmax(test_final, axis=1)]
    sub_df = pd.DataFrame({"id": test_df["id"], "model": preds})
    sub_path = WORK_DIR / "submission.parquet"
    sub_df.to_parquet(sub_path, index=False)
    validate_submission(sub_path, test_path, labels)
    print(f"Phase 15 Qwen27B+3BiCluster+Claude5 submission validated at {sub_path} ({len(sub_df)} rows) in {time.time() - RUN_START:.1f}s", flush=True)


if __name__ == "__main__":
    main()
