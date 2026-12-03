import flygym
import mujoco
import torch
from importlib.metadata import version, PackageNotFoundError

print("✅ Библиотеки успешно импортированы")

# Получаем версию FlyGym из метаданных пакета
try:
    print(f"✅ FlyGym version: {version('flygym')}")
except PackageNotFoundError:
    print("⚠️ Не удалось определить версию FlyGym")

print(f"✅ MuJoCo version: {mujoco.__version__}")
print(f"✅ PyTorch version: {torch.__version__}")

# Проверяем, видит ли PyTorch видеокарту
if torch.cuda.is_available():
    print(f"🚀 GPU detected: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ GPU not detected by PyTorch. Will run on CPU.")

print("\nВсё готово к симуляции!")