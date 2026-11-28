


clc;
clear;
close all;

% =========================================================
% PROGRAM PENYELESAIAN SPL DENGAN LIMA METODE
% 1. Eliminasi Gauss
% 2. Gauss-Jordan
% 3. Dekomposisi LU
% 4. Jacobi
% 5. Gauss-Seidel
% Variabel: p, q, r, s, t
% =========================================================


%% 1. INISIALISASI MATRIKS DAN PARAMETER

A = [ 5 -1 -1  0  0;
     -1  5 -1 -1  0;
     -1 -1  4 -1 -1;
      0  0  1  4 -2;
      0  1 -1  1  4 ];

b = [-1; 2; 6; 2; -1];

n = length(b);
tol = 0.001;
max_iter = 20;

AugG = [A, b];
AugJ = [A, b];

x_gauss = zeros(n,1);
x_gj = zeros(n,1);

L = eye(n);
U = zeros(n,n);
y = zeros(n,1);
x_lu = zeros(n,1);

x_jacobi = zeros(n,1);
xj_baru = zeros(n,1);
E_jacobi = Inf;
iter_jacobi = 0;

x_gs = zeros(n,1);
xgs_baru = zeros(n,1);
E_gs = Inf;
iter_gs = 0;

waktu = zeros(1,5);

disp('MATRIKS KOEFISIEN A:');
disp(A);

disp('VEKTOR KONSTANTA b:');
disp(b);

%% 2. METODE ELIMINASI GAUSS

fprintf('\n========== METODE ELIMINASI GAUSS ==========\n');

mulai = tic;

% Forward Elimination
for k = 1:n-1

    if abs(AugG(k,k)) < eps
        error('Pivot Gauss bernilai nol.');
    end

    for row = k+1:n

        faktor = AugG(row,k) / AugG(k,k);

        fprintf('Faktor pengali = %.6f\n', faktor);

        for col = k:n+1
            AugG(row,col) = AugG(row,col) ...
                - faktor * AugG(k,col);
        end

        AugG(row,k) = 0;
    end
end

disp('Matriks Segitiga Atas:');
disp(AugG);

% Backward Substitution
if abs(AugG(n,n)) < eps
    error('Pivot terakhir Gauss bernilai nol.');
end

for row = n:-1:1

    jumlah = 0;

    for col = row+1:n
        jumlah = jumlah + AugG(row,col) * x_gauss(col);
    end

    x_gauss(row) = ...
        (AugG(row,n+1) - jumlah) / AugG(row,row);
end

waktu(1) = toc(mulai);

disp('Hasil Eliminasi Gauss:');
disp(x_gauss);


%% 3. METODE GAUSS-JORDAN

fprintf('\n========== METODE GAUSS-JORDAN ==========\n');

mulai = tic;

for k = 1:n

    pivot = AugJ(k,k);

    if abs(pivot) < eps
        error('Pivot Gauss-Jordan bernilai nol.');
    end

    % Normalisasi Baris
    AugJ(k,:) = AugJ(k,:) / pivot;

    % Eliminasi Baris Lain
    for row = 1:n

        if row ~= k

            faktor = AugJ(row,k);

            AugJ(row,:) = ...
                AugJ(row,:) - faktor * AugJ(k,:);

            AugJ(row,k) = 0;
        end
    end
end

x_gj = AugJ(:,n+1);

waktu(2) = toc(mulai);

disp('Matriks Identitas Akhir:');
disp(AugJ);

disp('Hasil Gauss-Jordan:');
disp(x_gj);


%% 4. METODE DEKOMPOSISI LU (DOOLITTLE)

fprintf('\n========== METODE DEKOMPOSISI LU ==========\n');

mulai = tic;

% Pembentukan Matriks L dan U
for i = 1:n

    % Menghitung elemen U
    for j = i:n

        jumlah = 0;

        for k = 1:i-1
            jumlah = jumlah + L(i,k) * U(k,j);
        end

        U(i,j) = A(i,j) - jumlah;
    end

    if abs(U(i,i)) < eps
        error('Pivot LU bernilai nol.');
    end

    % Menghitung elemen L
    for j = i+1:n

        jumlah = 0;

        for k = 1:i-1
            jumlah = jumlah + L(j,k) * U(k,i);
        end

        L(j,i) = (A(j,i) - jumlah) / U(i,i);
    end
end

disp('Matriks L:');
disp(L);

disp('Matriks U:');
disp(U);

% Verifikasi A = L * U
disp('Verifikasi A = L * U:');
disp(L * U);

% Forward Substitution: L*y = b
for i = 1:n

    jumlah = 0;

    for j = 1:i-1
        jumlah = jumlah + L(i,j) * y(j);
    end

    y(i) = (b(i) - jumlah) / L(i,i);
end

disp('Vektor y:');
disp(y);

% Backward Substitution: U*x = y
for i = n:-1:1

    jumlah = 0;

    for j = i+1:n
        jumlah = jumlah + U(i,j) * x_lu(j);
    end

    x_lu(i) = (y(i) - jumlah) / U(i,i);
end

waktu(3) = toc(mulai);

disp('Hasil Dekomposisi LU:');
disp(x_lu);


%% 5. METODE ITERASI JACOBI

fprintf('\n========== METODE ITERASI JACOBI ==========\n');

mulai = tic;

for k = 1:max_iter

    xj_baru(1) = (-1 + x_jacobi(2) ...
        + x_jacobi(3)) / 5;

    xj_baru(2) = (2 + x_jacobi(1) ...
        + x_jacobi(3) + x_jacobi(4)) / 5;

    xj_baru(3) = (6 + x_jacobi(1) ...
        + x_jacobi(2) + x_jacobi(4) ...
        + x_jacobi(5)) / 4;

    xj_baru(4) = (2 - x_jacobi(3) ...
        + 2*x_jacobi(5)) / 4;

    xj_baru(5) = (-1 - x_jacobi(2) ...
        + x_jacobi(3) - x_jacobi(4)) / 4;

    E_jacobi = max(abs(xj_baru - x_jacobi));

    x_jacobi = xj_baru;
    iter_jacobi = k;

    if E_jacobi < tol
        break;
    end
end

waktu(4) = toc(mulai);

disp('Hasil Jacobi:');
disp(x_jacobi);

fprintf('Jumlah Iterasi = %d\n', iter_jacobi);
fprintf('Galat Iterasi Terakhir = %.9f\n', E_jacobi);


%% 6. METODE ITERASI GAUSS-SEIDEL

fprintf('\n========== METODE GAUSS-SEIDEL ==========\n');

mulai = tic;

for k = 1:max_iter

    xgs_baru(1) = (-1 + x_gs(2) ...
        + x_gs(3)) / 5;

    xgs_baru(2) = (2 + xgs_baru(1) ...
        + x_gs(3) + x_gs(4)) / 5;

    xgs_baru(3) = (6 + xgs_baru(1) ...
        + xgs_baru(2) + x_gs(4) ...
        + x_gs(5)) / 4;

    xgs_baru(4) = (2 - xgs_baru(3) ...
        + 2*x_gs(5)) / 4;

    xgs_baru(5) = (-1 - xgs_baru(2) ...
        + xgs_baru(3) - xgs_baru(4)) / 4;

    E_gs = max(abs(xgs_baru - x_gs));

    x_gs = xgs_baru;
    iter_gs = k;

    if E_gs < tol
        break;
    end
end

waktu(5) = toc(mulai);

disp('Hasil Gauss-Seidel:');
disp(x_gs);

fprintf('Jumlah Iterasi = %d\n', iter_gs);
fprintf('Galat Iterasi Terakhir = %.9f\n', E_gs);


%% 7. PERHITUNGAN GALAT ABSOLUT

x_acuan = x_gauss;

galat_jacobi = abs(x_acuan - x_jacobi);
galat_gs = abs(x_acuan - x_gs);


%% 8. MENAMPILKAN SOLUSI LIMA METODE

fprintf('\n========== HASIL PENYELESAIAN SPL ==========\n');

nama = {'Gauss','Gauss-Jordan','LU', ...
        'Jacobi','Gauss-Seidel'};

hasil = [x_gauss, x_gj, x_lu, x_jacobi, x_gs];

fprintf('%-16s %12s %12s %12s %12s %12s\n', ...
    'Metode','p','q','r','s','t');

for i = 1:5

    fprintf('%-16s %12.9f %12.9f %12.9f %12.9f %12.9f\n', ...
        nama{i}, hasil(1,i), hasil(2,i), ...
        hasil(3,i), hasil(4,i), hasil(5,i));
end

fprintf('\nStatus Jacobi: ');

if E_jacobi < tol
    fprintf('Memenuhi toleransi\n');
else
    fprintf('Tidak memenuhi toleransi\n');
end

fprintf('Status Gauss-Seidel: ');

if E_gs < tol
    fprintf('Memenuhi toleransi\n');
else
    fprintf('Tidak memenuhi toleransi\n');
end


%% 9. TABEL GALAT ABSOLUT

fprintf('\n========== TABEL GALAT ABSOLUT ==========\n');

variabel = {'p','q','r','s','t'};

fprintf('%-10s %13s %13s %13s %13s %13s\n', ...
    'Variabel','Acuan','Jacobi','Gauss-Seidel', ...
    'Galat Jacobi','Galat G-S');

for i = 1:n

    fprintf('%-10s %13.9f %13.9f %13.9f %13.9f %13.9f\n', ...
        variabel{i}, x_acuan(i), ...
        x_jacobi(i), x_gs(i), ...
        galat_jacobi(i), galat_gs(i));
end

fprintf('\nGalat Maksimum Jacobi = %.9f\n', ...
    max(galat_jacobi));

fprintf('Galat Maksimum Gauss-Seidel = %.9f\n', ...
    max(galat_gs));


%% 10. TABEL RUNNING TIME

fprintf('\n========== RUNNING TIME ==========\n');

fprintf('%-16s %16s\n', 'Metode', 'Waktu (detik)');

for i = 1:5

    fprintf('%-16s %16.9f\n', nama{i}, waktu(i));
end

[waktu_urut, indeks] = sort(waktu);

fprintf('\nMetode Tercepat: %s\n', nama{indeks(1)});
fprintf('Waktu = %.9f detik\n', waktu_urut(1));

fprintf('\nMetode Terlambat: %s\n', nama{indeks(end)});
fprintf('Waktu = %.9f detik\n', waktu_urut(end));

fprintf('\n============================================\n');
fprintf('PROGRAM SELESAI\n');
fprintf('============================================\n');
