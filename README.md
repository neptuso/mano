# 🖐️ mano

**Seguimiento de manos y reconocimiento de gestos en tiempo real** · **Real-time hand tracking & gesture recognition**

> 🌐 **Idiomas / Languages:** [🇦🇷 Español (Argentina)](#español-argentino) · [🇺🇸 English](#english) *(estructura preparada para sumar más idiomas en `docs/i18n/` en el futuro)*

---

## Español (Argentina)

Aplicación en Python que detecta puntos clave (*landmarks*) y esqueletos de hasta dos manos en tiempo real usando la cámara web, e identifica gestos geométricos con estabilización de etiquetas.

### Gestos soportados (v0.1.0)
- **Palma abierta** (*Open palm*)
- **Puño cerrado** (*Closed fist*)
- **Señal de paz / V** (*Peace sign*)
- **Señal de OK** (*OK sign*)

### Requisitos
- **Python 3.12**
- Cámara web funcional (para ejecución en vivo)
- Conexión a internet la primera vez que se ejecuta (descarga automática del modelo `hand_landmarker.task` si no está presente)

### Instalación y ejecución

Cloná el repositorio y entrá a la carpeta del proyecto:

```bash
git clone https://github.com/neptuso/mano.git
cd mano
```

#### Windows (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```
*(Si PowerShell bloquea la activación de scripts, ejecutá una sola vez: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*

#### Windows (CMD)
```cmd
py -3.12 -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```

#### macOS
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```
*(También podés hacer doble clic en `Start.command` después de instalar las dependencias. Si macOS solicita permisos de cámara, habilitalos en Configuración del Sistema > Privacidad y seguridad > Cámara para tu terminal o IDE).*

#### Linux (Ubuntu / Debian / Arch / Fedora)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```
*(En algunas distribuciones puede ser necesario instalar `python3.12-venv` y librerías de sistema para OpenCV como `libgl1` / `libglib2.0-0`).*

### Controles y opciones
- Presioná **`Q`** o **`Escape`** para cerrar la ventana.
- Usá `--camera 1` (o el índice que corresponda) si tenés más de una cámara conectada:
  ```bash
  python hand_tracking.py --camera 1
  ```

### Pruebas y verificación
Podés validar el modelo y la lógica de gestos sin necesidad de abrir la cámara:

```bash
python hand_tracking.py --self-test
python -m unittest discover -s tests -v
```

### Estructura del proyecto
- `hand_tracking.py`: carga del modelo, bucle de cámara, seguimiento y renderizado.
- `gestures.py`: reglas geométricas de gestos y estabilización de etiquetas.
- `models/hand_landmarker.task`: modelo preentrenado de MediaPipe (se descarga automáticamente si falta).
- `requirements.txt`: dependencias de Python.
- `Start.command`: lanzador rápido para macOS.
- `tests/`: pruebas automatizadas sin cámara.

### Notas técnicas
- La aplicación solicita captura a `1280×720` a `30 FPS` y limita las imágenes de inferencia a `640 px` de ancho; los FPS reales dependen de tu hardware.
- Oclusiones parciales o poses poco habituales pueden provocar errores de reconocimiento.

---

## English

Python application that detects hand landmarks and skeletons for up to two hands in real time via webcam, and classifies geometric gestures with label stabilization.

### Supported gestures (v0.1.0)
- **Open palm**
- **Closed fist**
- **Peace sign**
- **OK sign**

### Requirements
- **Python 3.12**
- A working webcam (for live tracking)
- Internet connection on the first run (automatically downloads `hand_landmarker.task` if missing)

### Setup & Run

Clone the repository and enter the project folder:

```bash
git clone https://github.com/neptuso/mano.git
cd mano
```

#### Windows (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```
*(If PowerShell blocks script execution, run once: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*

#### Windows (CMD)
```cmd
py -3.12 -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```

#### macOS
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```
*(Or double-click `Start.command` after installing dependencies. Allow camera access in System Settings > Privacy & Security > Camera for your terminal or IDE if prompted).*

#### Linux
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hand_tracking.py
```

### Controls & Options
- Press **`Q`** or **`Escape`** to quit.
- Use `--camera 1` to select a different camera index:
  ```bash
  python hand_tracking.py --camera 1
  ```

### Checks & Tests
Run camera-free verification checks:

```bash
python hand_tracking.py --self-test
python -m unittest discover -s tests -v
```

### Project files
- `hand_tracking.py`: model loading, camera loop, tracking, and drawing.
- `gestures.py`: gesture rules and label stabilization.
- `models/hand_landmarker.task`: MediaPipe pretrained model (downloaded automatically if missing).
- `requirements.txt`: Python dependencies.
- `Start.command`: macOS launcher.
- `tests/`: camera-free regression tests.

---

## Créditos y base del proyecto / Credits & Attribution

- **Proyecto base / Base project:** Basado originalmente en [chrisoh-zip/hand-tracking-model](https://github.com/chrisoh-zip/hand-tracking-model) (MediaPipe Hand Landmarker + reglas geométricas de gestos).
- **Modificaciones y evolución / Modifications & Maintenance:** Adaptado, documentado y evolucionado por **[neptuso](https://github.com/neptuso)** en [neptuso/mano](https://github.com/neptuso/mano).

## Licencia / License

Las modificaciones y nuevas funcionalidades de este repositorio se distribuyen bajo la licencia [MIT](LICENSE).
