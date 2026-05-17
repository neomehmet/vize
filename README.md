# vize
"""
Kullanmadan önce okuyunuz
31. satırda ve47. satırda gördüklerinis atp lis dosyası içindeki empedance admitance değerleridir, 
bu değerleri güncelleyerek kabloya ait katalog bilgilerini hesaplayabilirsiniz 
"""

import numpy as np

# ==========================================
# 1. MATRİS OKUMA FONKSİYONU
# ==========================================
def parse_atp_matrix(raw_data, size=6):
    """ATPDraw'dan kopyalanan metin formatındaki matrisi Numpy Complex array'e çevirir."""
    lines = [line.strip() for line in raw_data.split('\n') if line.strip()]
    real_parts = []
    imag_parts = []
    
    # Veriler her satır çifti için 1. satır Reel, 2. satır İmajiner olacak şekildedir.
    for i in range(0, len(lines), 2):
        real_row = [float(x) for x in lines[i].split()[:size]]
        imag_row = [float(x) for x in lines[i+1].split()[:size]]
        real_parts.append(real_row)
        imag_parts.append(imag_row)
        
    return np.array(real_parts, dtype=np.float64) + 1j * np.array(imag_parts, dtype=np.float64)


# ==========================================
# 2. HARDCODED HAM VERİLER (ATPDraw Çıktıları)
# ==========================================
# FLAT (DÜZ) DİZİLİM EMPEDANS MATRİSİ (Ohm/m)
FLAT_Z_RAW = """
  6.84576E-05  4.92441E-05  4.92441E-05  4.92442E-05  4.92441E-05  4.92441E-05
  6.80772E-04  5.38245E-04  4.94694E-04  6.21675E-04  5.38245E-04  4.94694E-04
  4.92441E-05  6.84576E-05  4.92441E-05  4.92441E-05  4.92442E-05  4.92441E-05
  5.38245E-04  6.80772E-04  5.38245E-04  5.38245E-04  6.21675E-04  5.38245E-04
  4.92441E-05  4.92441E-05  6.84576E-05  4.92441E-05  4.92441E-05  4.92442E-05
  4.94694E-04  5.38245E-04  6.80772E-04  4.94694E-04  5.38245E-04  6.21675E-04
  4.92442E-05  4.92441E-05  4.92441E-05  3.40525E-04  4.92441E-05  4.92441E-05
  6.21675E-04  5.38245E-04  4.94694E-04  6.21627E-04  5.38245E-04  4.94694E-04
  4.92441E-05  4.92442E-05  4.92441E-05  4.92441E-05  3.40525E-04  4.92441E-05
  5.38245E-04  6.21675E-04  5.38245E-04  5.38245E-04  6.21627E-04  5.38245E-04
  4.92441E-05  4.92441E-05  4.92442E-05  4.92441E-05  4.92441E-05  3.40525E-04
  4.94694E-04  5.38245E-04  6.21675E-04  4.94694E-04  5.38245E-04  6.21627E-04
"""

# TREFOIL (YONCA) DİZİLİM EMPEDANS MATRİSİ (Ohm/m)
TREFOIL_Z_RAW = """
  6.84576E-05  4.92441E-05  4.92494E-05  4.92442E-05  4.92441E-05  4.92494E-05
  6.80772E-04  5.69592E-04  5.69586E-04  6.21675E-04  5.69592E-04  5.69586E-04
  4.92441E-05  6.84576E-05  4.92494E-05  4.92441E-05  4.92442E-05  4.92494E-05
  5.69592E-04  6.80772E-04  5.69586E-04  5.69592E-04  6.21675E-04  5.69586E-04
  4.92494E-05  4.92494E-05  6.84682E-05  4.92494E-05  4.92494E-05  4.92548E-05
  5.69586E-04  5.69586E-04  6.80761E-04  5.69586E-04  5.69586E-04  6.21664E-04
  4.92442E-05  4.92441E-05  4.92494E-05  3.40525E-04  4.92441E-05  4.92494E-05
  6.21675E-04  5.69592E-04  5.69586E-04  6.21627E-04  5.69592E-04  5.69586E-04
  4.92441E-05  4.92442E-05  4.92494E-05  4.92441E-05  3.40525E-04  4.92494E-05
  5.69592E-04  6.21675E-04  5.69586E-04  5.69592E-04  6.21627E-04  5.69586E-04
  4.92494E-05  4.92494E-05  4.92548E-05  4.92494E-05  4.92494E-05  3.40536E-04
  5.69586E-04  5.69586E-04  6.21664E-04  5.69586E-04  5.69586E-04  6.21616E-04
"""

# ADMİTANS (KAPASİTANS) MATRİSİ (mho/m)
Y_RAW = """
  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00
  5.01928E-08  0.00000E+00  0.00000E+00 -5.01928E-08  0.00000E+00  0.00000E+00
  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00
  0.00000E+00  5.01928E-08  0.00000E+00  0.00000E+00 -5.01928E-08  0.00000E+00
  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00
  0.00000E+00  0.00000E+00  5.01928E-08  0.00000E+00  0.00000E+00 -5.01928E-08
  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00
 -5.01928E-08  0.00000E+00  0.00000E+00  3.55167E-07  0.00000E+00  0.00000E+00
  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00
  0.00000E+00 -5.01928E-08  0.00000E+00  0.00000E+00  3.55167E-07  0.00000E+00
  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00  0.00000E+00
  0.00000E+00  0.00000E+00 -5.01928E-08  0.00000E+00  0.00000E+00  3.55167E-07
"""

# ==========================================
# 3. KRON İNDİRGEMESİ VE SİMETRİK BİLEŞENLER
# ==========================================
def perform_kron_reduction(Z_full):
    """6x6 Matrisi kılıf akımlarını sıfır kabul ederek 3x3 Faz matrisine indirger."""
    Zcc = Z_full[0:3, 0:3] # Çekirdek (Core)
    Zcs = Z_full[0:3, 3:6] # Çekirdek-Kılıf Karşılıklı
    Zsc = Z_full[3:6, 0:3] # Kılıf-Çekirdek Karşılıklı
    Zss = Z_full[3:6, 3:6] # Kılıf (Sheath)
    
    # Z_red = Zcc - Zcs * Zss^-1 * Zsc
    Z_red = Zcc - Zcs @ np.linalg.inv(Zss) @ Zsc
    return Z_red

def get_symmetrical_components(Z_3x3_per_meter):
    """3x3 Faz matrisini Simetrik Bileşenlere çevirir (km başına)."""
    # 1. Matrisi Ohm/m'den Ohm/km'ye çevir
    Z_3x3_km = Z_3x3_per_meter * 1000 
    
    # 2. Fortescue (A) Matrisini Oluştur
    a = np.exp(1j * 2 * np.pi / 3) # -0.5 + j0.866
    A = np.array([
        [1, 1, 1],
        [1, a**2, a],
        [1, a, a**2]
    ])
    A_inv = np.linalg.inv(A)
    
    # 3. Dönüşüm: Z012 = A_inv * Z * A
    Z_seq = A_inv @ Z_3x3_km @ A
    
    # Sonuçları ayıkla
    Z0 = Z_seq[0, 0] # Sıfır Bileşen
    Z1 = Z_seq[1, 1] # Pozitif Bileşen
    
    return {
        'R1': np.real(Z1), 'X1': np.imag(Z1),
        'R0': np.real(Z0), 'X0': np.imag(Z0)
    }

# ==========================================
# 4. HESAPLAMALARI ÇALIŞTIR VE EKRANA YAZDIR
# ==========================================
# Verileri parse et
Z_flat_full = parse_atp_matrix(FLAT_Z_RAW)
Z_trefoil_full = parse_atp_matrix(TREFOIL_Z_RAW)
Y_full = parse_atp_matrix(Y_RAW)

# Kron İndirgemesi Yap
Z_flat_red = perform_kron_reduction(Z_flat_full)
Z_trefoil_red = perform_kron_reduction(Z_trefoil_full)

# Simetrik Bileşenlere Çevir (Ohm/km)
flat_seq = get_symmetrical_components(Z_flat_red)
trefoil_seq = get_symmetrical_components(Z_trefoil_red)

# --- ŞARJ VE KAYIP HESAPLAMALARI (154 kV) ---
f = 50.0 # Frekans (Hz)
w = 2 * np.pi * f
U_line = 154000.0 # 154 kV
U_phase = U_line / np.sqrt(3) # ~88.9 kV
tan_delta = 0.001 # XLPE tipik kayıp faktörü

# Çalışma Kapasitansını Çıkar (Admitans Matrisinden, uF/km)
# Y11 = Y_core_self + Y_core_sheath. Kapasitans = B / w
Y_core_imag = np.imag(Y_full[0, 0]) # mho/m
C_Farad_per_meter = Y_core_imag / w
C_uF_per_km = C_Farad_per_meter * 1000 * 1e6 # uF/km

# Şarj Akımı (Ic)
C_F_per_km = C_uF_per_km * 1e-6
I_charging = w * C_F_per_km * U_phase # Amper/km

# Reaktif Güç (Qc) - 3 Faz için
Q_reactive = 3 * U_phase * I_charging # VAR/km
Q_reactive_MVAR = Q_reactive / 1e6 # MVAR/km

# Dielektrik Kayıp (Pd)
P_dielectric = w * C_F_per_km * (U_phase**2) * tan_delta # Watt/km
P_dielectric_kW = P_dielectric / 1000 # kW/km

# --- SONUÇLARI YAZDIR ---
print("="*60)
print(" 154 kV TEK DAMARLI (HV) KABLO TEKNİK ANALİZ SONUÇLARI")
print("="*60)

print("\n1. SİMETRİK BİLEŞEN EMPEDANSLARI (Ohm/km)")
print("-" * 40)
print(f"{'Parametre':<25} | {'FLAT DİZİLİM':<15} | {'TREFOIL DİZİLİM'}")
print(f"{'R1 (Pozitif Direnç)':<25} | {flat_seq['R1']:<15.4f} | {trefoil_seq['R1']:.4f}")
print(f"{'X1 (Pozitif Reaktans)':<25} | {flat_seq['X1']:<15.4f} | {trefoil_seq['X1']:.4f}")
print(f"{'R0 (Sıfır Direnç)':<25} | {flat_seq['R0']:<15.4f} | {trefoil_seq['R0']:.4f}")
print(f"{'X0 (Sıfır Reaktans)':<25} | {flat_seq['X0']:<15.4f} | {trefoil_seq['X0']:.4f}")

print("\n2. 154 kV İŞLETME VE ŞARJ PARAMETRELERİ (km başına)")
print("-" * 40)
print(f"Çalışma Kapasitansı (C)   : {C_uF_per_km:.4f} uF/km")
print(f"Şarj Akımı (Ic)           : {I_charging:.4f} Amper/km")
print(f"Üretilen Reaktif Güç (Qc) : {Q_reactive_MVAR:.4f} MVAR/km")
print(f"Dielektrik Kayıp (Pd)     : {P_dielectric_kW:.4f} kW/km")
print("="*60)
