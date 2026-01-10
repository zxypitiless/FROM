"""
测试新添加的模型变体是否可以正常工作
"""
import torch
import sys
sys.path.append('.')

from lib.models.fpn import (
    LResNet50E_IR_Occ_CBAM,
    LResNet50E_IR_Occ_CBAM_SA,
    LResNet50E_IR_Occ_SA
)

def test_model(model, model_name):
    """测试模型前向传播"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # 创建测试输入
    x = torch.randn(2, 3, 112, 96).to(device)
    
    try:
        with torch.no_grad():
            outputs = model(x)
            fc_mask, mask, vec, fc = outputs
            
            print(f"\n✅ {model_name} 测试通过!")
            print(f"   - fc_mask shape: {fc_mask.shape}")
            print(f"   - mask shape: {mask.shape}")
            print(f"   - vec shape: {vec.shape}")
            print(f"   - fc shape: {fc.shape}")
            return True
    except Exception as e:
        print(f"\n❌ {model_name} 测试失败: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("测试新添加的模型变体")
    print("=" * 60)
    
    results = []
    
    # 测试基础版 + CBAM（不加自注意力）
    print("\n1. 测试 LResNet50E_IR_Occ_CBAM (基础版 + CBAM)")
    results.append(test_model(LResNet50E_IR_Occ_CBAM(num_mask=101), "LResNet50E_IR_Occ_CBAM"))
    
    # 测试 CBAM + 自注意力
    print("\n2. 测试 LResNet50E_IR_Occ_CBAM_SA (CBAM + 自注意力)")
    results.append(test_model(LResNet50E_IR_Occ_CBAM_SA(num_mask=101), "LResNet50E_IR_Occ_CBAM_SA"))
    
    # 测试仅自注意力（已存在）
    print("\n3. 测试 LResNet50E_IR_Occ_SA (仅自注意力)")
    results.append(test_model(LResNet50E_IR_Occ_SA(num_mask=101), "LResNet50E_IR_Occ_SA"))
    
    print("\n" + "=" * 60)
    if all(results):
        print("✅ 所有模型测试通过!")
    else:
        print("❌ 部分模型测试失败")
    print("=" * 60)

