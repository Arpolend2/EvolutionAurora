Name:       ru.arpolend.evolution
Summary:    Эволюция для Aurora OS
Version:    1.0.1
Release:    1
License:    GPL-3.0-only
Source0:    %{name}-%{version}.tar.bz2

BuildRequires: pkgconfig(auroraapp)
BuildRequires: pkgconfig(Qt5Core)
BuildRequires: pkgconfig(Qt5Gui)
BuildRequires: pkgconfig(Qt5Qml)
BuildRequires: pkgconfig(Qt5Quick)
Requires:   sailfishsilica-qt5 >= 0.10.9

%description
Локальная игра «Эволюция» по базовой колоде.

%prep
%autosetup

%build
%qmake5
%make_build

%install
%make_install
install -Dm644 ../../LICENSE %{buildroot}%{_datadir}/%{name}/LICENSE
chmod 644 %{buildroot}%{_datadir}/applications/%{name}.desktop
find %{buildroot}%{_datadir}/%{name}/qml -type f -exec chmod 644 {} +
find %{buildroot}%{_datadir}/icons -type f -exec chmod 644 {} +

%files
%license %{_datadir}/%{name}/LICENSE
%{_bindir}/%{name}
%{_datadir}/applications/%{name}.desktop
%{_datadir}/%{name}/qml
%{_datadir}/icons/hicolor/86x86/apps/%{name}.png
%{_datadir}/icons/hicolor/108x108/apps/%{name}.png
%{_datadir}/icons/hicolor/128x128/apps/%{name}.png
%{_datadir}/icons/hicolor/172x172/apps/%{name}.png
