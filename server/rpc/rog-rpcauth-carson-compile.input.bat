@echo off
rem rpcauth-carson-compile.input.bat - syntax/compile check of the rebased auth
rem files for Carson's tree (auth.cpp, transport.cpp) with VS2019 cl. His tree's
rem ggml headers are not on this box, so b11886's ggml/include and ggml/src
rem stand in for ggml-impl.h; the full build on the big PC is the real test.
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -products * -property installationPath`) do set VS=%%i
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set SRC=%~dp0carson-tree-rpcauth\ggml\src\ggml-rpc
set INC=/I C:\Users\claude\llama.cpp-rpcauth\ggml\include /I C:\Users\claude\llama.cpp-rpcauth\ggml\src
cd /d %TEMP%
cl /nologo /c /std:c++17 /EHsc /W3 /DNOMINMAX %INC% "%SRC%\auth.cpp" "%SRC%\transport.cpp" > "%~dp0rpcauth-carson-compile.output.log" 2>&1
echo exit %ERRORLEVEL% >> "%~dp0rpcauth-carson-compile.output.log"
del auth.obj transport.obj 2>nul
