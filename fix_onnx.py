import onnx
import onnx_graphsurgeon as gs
import numpy as np

def fix_int64_to_int32(onnx_path, save_path):
    print(f"Loading model: {onnx_path}")
    graph = gs.import_onnx(onnx.load(onnx_path))

    count = 0
    # Duyệt qua tất cả các tensor trong đồ thị
    for tensor in graph.tensors().values():
        # Nếu tìm thấy tensor kiểu INT64 (kiểu số 7 trong ONNX)
        if tensor.dtype == np.int64:
            tensor.dtype = np.int32
            count += 1
            
    # Duyệt qua các node để xử lý các thuộc tính (attributes) nếu cần
    for node in graph.nodes:
        if node.op == 'Constant':
            # Ép kiểu dữ liệu của các node Constant
            val = node.attrs['value'].values
            if val.dtype == np.int64:
                node.attrs['value'].values = val.astype(np.int32)
                count += 1

    print(f"Done! Changed {count} tensors/attributes from INT64 to INT32.")
    
    # Làm sạch đồ thị (loại bỏ các node mồ côi sau khi sửa)
    graph.cleanup().toposort()
    
    # Xuất ra file mới
    onnx.save(gs.export_onnx(graph), save_path)
    print(f"Saved optimized model to: {save_path}")

if __name__ == "__main__":
    fix_int64_to_int32("yolov8n.onnx", "yolov8n_int32.onnx")