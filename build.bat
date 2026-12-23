@echo off
rem Configure and build fabclash (C++ core, CUDA backend, Python module) with MSVC + Ninja.
rem Usage:  build.bat [extra cmake -D options]      e.g.  build.bat -DFABCLASH_CUDA=OFF
setlocal
set "ROOT=%~dp0"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo [build] vswhere.exe not found - install Visual Studio 2022 with the C++ workload.
  exit /b 1
)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT (
  echo [build] No Visual Studio installation with the x64 C++ tools was found.
  exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
if errorlevel 1 exit /b 1

set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [build] %PY% not found - create the virtual environment first, see README.md.
  exit /b 1
)
for /f "usebackq tokens=*" %%i in (`"%PY%" -m pybind11 --cmakedir`) do set "PB11=%%i"

cmake -S "%ROOT%." -B "%ROOT%build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl ^
  -DPython_EXECUTABLE="%PY%" -Dpybind11_DIR="%PB11%" %*
if errorlevel 1 exit /b 1
cmake --build "%ROOT%build"
if errorlevel 1 exit /b 1
echo [build] OK
