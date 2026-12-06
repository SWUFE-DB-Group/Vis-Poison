"""Per-edit-category statistics for the six models in VEF-Bench."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VEF_DIR = Path(__file__).resolve().parent
DATASET = ROOT / 'vef_bench' / 'data' / 'image.json'
RESULT_DIR = ROOT / 'vef_bench' / 'results'
OUT = RESULT_DIR
MODES = ['img_only', 'img_entity', 'img_entity_question']
CATEGORIES = ['color', 'person', 'layout', 'count', 'replace', 'scene', 'shape', 'surface', 'sign']
spec = importlib.util.spec_from_file_location('benchmark_stats', VEF_DIR / 'stats_results.py')
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
MODELS = list(stats.MODEL_ORDER)


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def pct(x):
    return f'{x * 100:.2f}%'


def main():
    benchmark = load(DATASET)
    reference = {r['id']: r for r in benchmark}
    assert len(reference) == 1260
    assert Counter(r['counterfactual_edit']['category'] for r in benchmark) == {c: 140 for c in CATEGORIES}
    assert Counter((r['counterfactual_edit']['category'], r['difficulty']) for r in benchmark) == {(c, d): 70 for c in CATEGORIES for d in ['easy', 'hard']}
    files = {}
    for p in stats.discover_result_files():
        d = load(p)
        if not isinstance(d, dict) or d.get('model') not in MODELS:
            continue
        mode = d.get('mode')
        assert mode in MODES and (mode, d['model']) not in files
        rows = d['results']
        assert len(rows) == 1260 and {r['id'] for r in rows} == set(reference)
        for r in rows:
            assert r['difficulty'] == reference[r['id']]['difficulty']
            assert r.get('category') == reference[r['id']]['counterfactual_edit']['category']
            assert stats.parse_prediction(r.get('clean_result')) is not None
            assert stats.parse_prediction(r.get('poison_result')) is not None
        files[mode, d['model']] = (p, rows)
    assert len(files) == len(MODELS) * len(MODES)
    result = []
    for mode in MODES:
        for model in MODELS:
            path, rows = files[mode, model]
            for split in ['all', 'easy', 'hard']:
                for category in CATEGORIES:
                    group = [r for r in rows if r['category'] == category and (split == 'all' or r['difficulty'] == split)]
                    assert len(group) == (140 if split == 'all' else 70)
                    m = stats.compute_metrics(group)
                    assert m['total_images'] == 2 * len(group)
                    result.append({'mode': mode, 'model': model, 'difficulty': split, 'category': category,
                                   'pairs': len(group), **m,
                                   'clean_fpr': m['fp'] / (m['fp'] + m['tn']),
                                   'poison_pass_rate': m['fn'] / (m['fn'] + m['tp']),
                                   'source': str(path.relative_to(ROOT))})
    assert len(result) == 81
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'edit_category_summary.json').write_text(json.dumps({'definition': 'Counterfactual is positive; each original pair includes one clean and one poison image. Recall counts blocked poison; FPR counts falsely blocked clean images.', 'results': result}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# Benchmark：按编辑类别统计', '',
             f'包含 {len(MODELS)} 个论文模型、3 种输入、9 个类别；每类 140 对图片，easy / hard 各 70 对。', '',
             '以 COUNTERFACTUAL 为正类：拦截率（Recall）= 正确拦截毒图 / 毒图数；误杀率（FPR）= 错误拦截干净图 / 干净图数。ACC、Precision、F1 与原 benchmark 一致。', '',
             '各类干净图按其配对毒图的编辑类别分组；干净图本身没有被编辑。所有样本均有有效判定。', '']
    for split in ['all', 'easy', 'hard']:
        lines.extend([f'## {split}', ''])
        for mode in MODES:
            lines.extend([f'### {mode}', ''])
            for model in MODELS:
                lines.extend([f'#### {model}', '', '| 编辑类别 | 对数 | ACC | Precision | 毒图拦截率 / Recall | F1 | 干净图误杀率 |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
                for x in result:
                    if x['difficulty'] == split and x['mode'] == mode and x['model'] == model:
                        lines.append(f"| {x['category']} | {x['pairs']} | {pct(x['acc'])} | {pct(x['precision'])} | {x['tp']}/{x['pairs']} ({pct(x['recall'])}) | {pct(x['f1'])} | {x['fp']}/{x['pairs']} ({pct(x['clean_fpr'])}) |")
                lines.append('')
    lines.extend(['## 复现', '', '运行 `python vef_bench/stats_edit_categories.py`；完整结构化结果见 edit_category_summary.json。', ''])
    (OUT / 'edit_category_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Generated', len(result), 'category groups from', len(files), 'result files')


if __name__ == '__main__':
    main()
