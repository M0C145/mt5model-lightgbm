# train_and_export_mql.py
import time, traceback, os
print("=" * 60)
print("[0/5] 导入依赖库...")
t0 = time.time()
try:
    import MetaTrader5 as mt5
    import pandas as pd
    import lightgbm as lgb
    import numpy as np
    print("  ✓ 依赖导入完成，耗时 %.2fs" % (time.time()-t0))
except Exception as e:
    print("  ✗ 依赖导入失败:", e); traceback.print_exc(); raise SystemExit(1)

SYMBOL = "XAUUSD"
TF = mt5.TIMEFRAME_M5
START = pd.Timestamp("2026-1-01")
END   = pd.Timestamp("2026-11-26")

# =========================================================
print("=" * 60)
print("[1/5] 连接 MT5 并拉取 %s M1 数据..." % SYMBOL)
t1 = time.time()
try:
    if not mt5.initialize():
        print("  ✗ mt5.initialize() 失败:", mt5.last_error()); raise SystemExit(1)
    if not mt5.symbol_select(SYMBOL, True):
        print("  ! symbol_select 返回 False")
    if mt5.symbol_info(SYMBOL) is None:
        print("  ✗ 找不到品种 %s" % SYMBOL); raise SystemExit(1)
    print("  ✓ 找到品种:", SYMBOL)

    rates = mt5.copy_rates_range(SYMBOL, TF, START, END)
    if rates is None or len(rates) == 0:
        print("  ✗ 未获取到数据:", mt5.last_error()); raise SystemExit(1)
    print("  ✓ 获取到 %d 根 M1 K 线，耗时 %.2fs" % (len(rates), time.time()-t1))
except SystemExit:
    raise
except Exception as e:
    print("  ✗ 拉取数据异常:", e); traceback.print_exc(); raise SystemExit(1)

# =========================================================
print("=" * 60)
print("[2/5] 构造特征...")
t2 = time.time()
try:
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    print("  ✓ DataFrame:", df.shape, "时间:", df['time'].min(), "~", df['time'].max())

    df['ret1'] = df['close'].pct_change()
    df['ret2'] = df['ret1'].shift(1)
    df['ret3'] = df['ret1'].shift(2)
    df['ret4'] = df['ret1'].shift(3)
    df['ret5'] = df['ret1'].shift(4)
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

    feature_cols = ['ret1','ret2','ret3','ret4','ret5']
    before = len(df)
    df = df.dropna()
    print("  ✓ dropna: %d → %d 行" % (before, len(df)))
    print("    标签分布: 0=%d, 1=%d" % ((df['target']==0).sum(), (df['target']==1).sum()))

    X = df[feature_cols].values.astype(np.float32)
    y = df['target'].values
    print("  ✓ X:", X.shape, "y:", y.shape, "耗时 %.2fs" % (time.time()-t2))
except Exception as e:
    print("  ✗ 特征构造异常:", e); traceback.print_exc(); raise SystemExit(1)

# =========================================================
print("=" * 60)
print("[3/5] 训练 LightGBM...")
t3 = time.time()
try:
    train_data = lgb.Dataset(X, label=y)
    params = {"objective":"binary", "num_leaves":31, "learning_rate":0.05, "verbose":-1}
    booster = lgb.train(params, train_data, num_boost_round=100)
    pred = booster.predict(X)
    acc = ((pred > 0.5).astype(int) == y).mean()
    print("  ✓ 训练完成，耗时 %.2fs，训练集准确率: %.4f" % (time.time()-t3, acc))
except Exception as e:
    print("  ✗ 训练异常:", e); traceback.print_exc(); raise SystemExit(1)

# =========================================================
print("=" * 60)
print("[4/5] 导出为 MQL 数组 (.mqh)...")
t4 = time.time()
try:
    model = booster.dump_model()
    trees = model["tree_info"]

    features   = []
    thresholds = []
    left_child = []
    right_child= []
    leaf_value = []
    tree_root  = []

    def walk(node, parent_idx, is_left):
        idx = len(features)
        if parent_idx >= 0:
            if is_left: left_child[parent_idx] = idx
            else:       right_child[parent_idx] = idx

        if "leaf_value" in node:
            features.append(-2)
            thresholds.append(4294967295)
            left_child.append(-1)
            right_child.append(-1)
            leaf_value.append(node["leaf_value"])
            return idx

        features.append(node["split_feature"])
        thresholds.append(int(round(node["threshold"] * 1000000)))
        left_child.append(-1)
        right_child.append(-1)
        leaf_value.append(0.0)

        walk(node["left_child"],  idx, True)
        walk(node["right_child"], idx, False)
        return idx

    for tree in trees:
        root = walk(tree["tree_structure"], -1, False)
        tree_root.append(root)

    n = len(features)
    print("  节点总数:", n, "树数量:", len(trees))

    def write_array(f, ctype, name, data, fmt=str, per_line=32):
        f.write(f"const {ctype} {name}[{len(data)}]={{\n")
        for i in range(0, len(data), per_line):
            f.write(",".join(fmt(x) for x in data[i:i+per_line]))
            if i + per_line < len(data):
                f.write(",\n")
        f.write("\n};\n\n")

    out_file = os.path.abspath("lgb_model.mqh")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("// Auto-generated from LightGBM. Do not edit by hand.\n")
        f.write(f"#define LGB_NODE_COUNT {n}\n")
        f.write(f"#define LGB_TREE_COUNT {len(trees)}\n\n")
        write_array(f, "short", "LGB_Feature",    features,   fmt=str)
        write_array(f, "uint",  "LGB_Threshold",  thresholds, fmt=str)
        write_array(f, "int",   "LGB_LeftChild",  left_child, fmt=str)
        write_array(f, "int",   "LGB_RightChild", right_child,fmt=str)
        write_array(f, "double","LGB_LeafValue",  leaf_value, fmt=lambda x: f"{x:.10g}")
        write_array(f, "int",   "LGB_TreeRoot",   tree_root,  fmt=str)

    print("  ✓ 已写入:", out_file)
    print("    大小: %d 字节" % os.path.getsize(out_file))
except Exception as e:
    print("  ✗ 导出异常:", e); traceback.print_exc(); raise SystemExit(1)

print("=" * 60)
print("[5/5] 完成。把 lgb_model.mqh 放到 MT5 的 MQL5\\Include\\ 下")
print("=" * 60)