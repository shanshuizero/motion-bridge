Unicode True
!include "MUI2.nsh"
!include "FileFunc.nsh"
Name "Motion Bridge Backend 1.0.0"
OutFile "MB_SETUP_PATH"
InstallDir "$LOCALAPPDATA\Motion Bridge Backend\1.0.0"
RequestExecutionLevel user
SetCompressor zlib
SetDatablockOptimize off
ShowInstDetails show
ShowUninstDetails show
!define REGKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\MotionBridgeBackend100"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
Section "Backend"
    SetShellVarContext current
    IfFileExists "$INSTDIR\*.*" 0 fresh
    MessageBox MB_OK|MB_ICONSTOP "目标路径已有内容。请先卸载这一版本，或使用便携包。" /SD IDOK
    SetErrorLevel 2
    Abort
fresh:
    SetOutPath "$INSTDIR"
    File /r "MB_APP_PATH\*.*"
    IfErrors failed
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    IfErrors failed
    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/ISOLATED" $1
    IfErrors register done
register:
    WriteRegStr HKCU "${REGKEY}" "DisplayName" "Motion Bridge Backend 1.0.0"
    WriteRegStr HKCU "${REGKEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${REGKEY}" "DisplayVersion" "1.0.0"
    WriteRegStr HKCU "${REGKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    CreateDirectory "$SMPROGRAMS\Motion Bridge Backend"
    CreateShortcut "$SMPROGRAMS\Motion Bridge Backend\Motion Bridge CLI.lnk" "$SYSDIR\cmd.exe" '/K ""$INSTDIR\mb.cmd" --help"'
    CreateShortcut "$SMPROGRAMS\Motion Bridge Backend\使用说明.lnk" "$INSTDIR\README.txt"
    Goto done
failed:
    SetErrorLevel 3
    Abort
done:
SectionEnd
Section "Uninstall"
    SetShellVarContext current
    ReadRegStr $0 HKCU "${REGKEY}" "InstallLocation"
    StrCmp $0 "$INSTDIR" 0 files
    DeleteRegKey HKCU "${REGKEY}"
    Delete "$SMPROGRAMS\Motion Bridge Backend\Motion Bridge CLI.lnk"
    Delete "$SMPROGRAMS\Motion Bridge Backend\使用说明.lnk"
    RMDir "$SMPROGRAMS\Motion Bridge Backend"
files:
    !include "remove-installed.nsh"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
SectionEnd
