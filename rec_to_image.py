import mxnet as mx
import cv2
import os

# === 路径配置 ===
rec_path = "data/datasets/faces_webface_112x112/train.rec"
idx_path = "data/datasets/faces_webface_112x112/train.idx"
save_dir = "data/datasets/faces_webface_112x112/images"

os.makedirs(save_dir, exist_ok=True)

# === 打开 MXNet RecordIO ===
imrec = mx.recordio.MXIndexedRecordIO(idx_path, rec_path, 'r')
keys = list(imrec.keys)
print(f"📦 Total entries in .rec: {len(keys)}")

ok_count = 0
bad_count = 0

# === 主循环 ===
for i in keys:
    try:
        item = imrec.read_idx(i)
        if not item:
            bad_count += 1
            continue

        header, img = mx.recordio.unpack_img(item)
        if img is None or len(img) == 0:
            bad_count += 1
            continue

        # 提取类别标签
        label = int(header.label) if not isinstance(header.label, list) else int(header.label[0])

        # 按类别ID建立文件夹
        person_dir = os.path.join(save_dir, f"{label:05d}")
        os.makedirs(person_dir, exist_ok=True)

        # 保存图片
        out_path = os.path.join(person_dir, f"{i:06d}.jpg")
        cv2.imwrite(out_path, img)
        ok_count += 1

        # 每 10000 张打印一次进度
        if ok_count % 10000 == 0:
            print(f"✅ Saved {ok_count} images... (label {label})")

    except Exception as e:
        print(f"❌ Record {i} error: {e}")
        bad_count += 1

# === 总结输出 ===
print("\n✅ Extraction complete.")
print(f"🖼️ Successfully saved: {ok_count}")
print(f"⚠️ Failed or skipped: {bad_count}")
print(f"📁 Total folders: {len(os.listdir(save_dir))}")
