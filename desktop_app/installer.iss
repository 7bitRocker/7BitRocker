; Inno Setup 6 script for 7-Bit Rocker (Windows x64)
; Can be compiled standalone (`ISCC.exe installer.iss`) or parameterized via
; `desktop_app\build_release.ps1`.

#ifndef MyAppName
  #define MyAppName "7-Bit Rocker"
#endif
#ifndef MyAppVersion
  #define MyAppVersion "1.0.1"
#endif
#ifndef MyEdition
  #define MyEdition "full"
#endif
#ifndef MyEditionSuffix
  #define MyEditionSuffix ""
#endif
#ifndef MyAppId
  #define MyAppId "{{B7D2F4A1-8E3C-4F92-A7C1-7B1700000001}"
#endif
#ifndef MySourceDir
  #define MySourceDir "dist\7-Bit-Rocker"
#endif
#ifndef MyOutputDir
  #define MyOutputDir "release"
#endif
#ifndef MyLicenseFile
  #define MyLicenseFile "..\LICENSE"
#endif
#ifndef MyIconFile
  #define MyIconFile "assets\icons\7br_icon.ico"
#endif

[Setup]
AppId={#MyAppId}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} v{#MyAppVersion}
AppPublisher=Second Chance Audio LLC
AppPublisherURL=https://github.com/7bitRocker/7BitRocker
AppSupportURL=https://github.com/7bitRocker/7BitRocker/issues
AppUpdatesURL=https://github.com/7bitRocker/7BitRocker/releases
DefaultDirName={autopf}\7-Bit Rocker
DefaultGroupName=7-Bit Rocker
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile={#MyLicenseFile}
OutputDir={#MyOutputDir}
OutputBaseFilename=7-Bit-Rocker-Setup-v{#MyAppVersion}{#MyEditionSuffix}-win64
SetupIconFile={#MyIconFile}
UninstallDisplayIcon={app}\7-Bit-Rocker.exe
Compression=lzma2/fast
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\7-Bit-Rocker.exe"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\7-Bit-Rocker.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\7-Bit-Rocker.exe"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
