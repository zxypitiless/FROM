# test_read.py
import lmdb, pyarrow as pa, pickle
from lib.datasets.dataset import WebFace_LMDB  # 根据你实际导入路径调整
import time

ds = WebFace_LMDB("data/datasets/CASIA-112x96-LMDB.lmdb", mode='Mask', transform=None)
print("Dataset len:", len(ds))

# 只读取前 N 条并尝试两种反序列化（pickle first）
N = 200
for i in range(N):
    try:
        # call __getitem__ but avoid transforms: directly read bytes to isolate
        ds._init_db()
        with ds.env.begin(write=False) as txn:
            b = txn.get(ds.keys[i])
        # try pickle first (fast)
        try:
            obj = pickle.loads(b)
            src = "pickle"
        except Exception:
            obj = pa.deserialize(b)
            src = "pyarrow"
        print(f"{i}: ok ({src})")
    except Exception as e:
        print(f"{i}: exception: {e}")
        break
    time.sleep(0.01)
print("done")
