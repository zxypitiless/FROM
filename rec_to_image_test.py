import mxnet as mx

rec_path = "data/datasets/faces_webface_112x112/train.rec"
idx_path = "data/datasets/faces_webface_112x112/train.idx"

imrec = mx.recordio.MXIndexedRecordIO(idx_path, rec_path, 'r')
keys = list(imrec.keys)
print("Total keys:", len(keys))

# 查看最后 10 条记录内容长度
for k in keys[-10:]:
    item = imrec.read_idx(k)
    print(f"Key {k} -> item length: {len(item) if item else 0}")
