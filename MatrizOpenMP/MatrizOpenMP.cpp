// =================================================================
// CONFIGURAÇÕES DE COMPILAÇÃO
// =================================================================
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define _CRT_SECURE_NO_WARNINGS

#include <iostream>
#include <vector>
#include <omp.h>
#include <iomanip>
#include <cstdlib>
#include <string>

// Inclusão do OpenCL
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

using namespace std;

// =================================================================
// CONFIGURAÇÕES DO TESTE
// =================================================================
const int N = 6000;

// =================================================================
// KERNEL OPENCL (O código C que roda dentro da Placa de Vídeo)
// =================================================================
const char* kernelSource = R"(
__kernel void matrizMul(__global const double* A, 
                        __global const double* B, 
                        __global double* C, 
                        const int N) {
    
    // Identifica qual "fio" (thread) da GPU está rodando
    int row = get_global_id(0); 
    int col = get_global_id(1); 
    
    if (row < N && col < N) {
        double sum = 0.0;
        for (int k = 0; k < N; k++) {
            // Acesso direto à memória de vídeo (VRAM)
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
)";

// =================================================================
// FUNÇÕES AUXILIARES
// =================================================================
void inicializarMatriz(vector<vector<double>>& M) {
#pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            M[i][j] = static_cast<double>(rand()) / RAND_MAX;
        }
    }
}

// A GPU precisa de um vetor plano (1D), não vetor de vetores
void aplanarMatriz(const vector<vector<double>>& M_2D, vector<double>& M_1D) {
#pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            M_1D[i * N + j] = M_2D[i][j];
        }
    }
}

// =================================================================
// 1. SEQUENCIAL (Lento)
// =================================================================
void multiplicarSequencial(const vector<vector<double>>& A, const vector<vector<double>>& B, vector<vector<double>>& C) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++) sum += A[i][k] * B[k][j];
            C[i][j] = sum;
        }
    }
}

// =================================================================
// 2. PARALELO SIMPLES (OpenMP Naive)
// =================================================================
void multiplicarParalelaSimples(const vector<vector<double>>& A, const vector<vector<double>>& B, vector<vector<double>>& C) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++) sum += A[i][k] * B[k][j]; // Cache Miss aqui
            C[i][j] = sum;
        }
    }
}

// =================================================================
// 3. PARALELO OTIMIZADO (OpenMP + Transposta)
// =================================================================
void multiplicarParalelaOtimizada(const vector<vector<double>>& A, const vector<vector<double>>& B, vector<vector<double>>& C) {
    vector<vector<double>> B_T(N, vector<double>(N));

    // Transposição
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) B_T[i][j] = B[j][i];

    // Multiplicação com acesso linear
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++) sum += A[i][k] * B_T[j][k]; // Cache Hit!
            C[i][j] = sum;
        }
    }
}

// =================================================================
// 4. GPU (OpenCL - AMD RX 6750XT)
// =================================================================
void multiplicarGPU_OpenCL(const vector<double>& A_flat, const vector<double>& B_flat, vector<double>& C_flat) {
    cl_int err;

    // Setup Básico OpenCL
    cl_platform_id platform; clGetPlatformIDs(1, &platform, NULL);
    cl_device_id device; clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);

    // Alocar na VRAM
    size_t bytes = N * N * sizeof(double);
    cl_mem d_A = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, NULL, NULL);
    cl_mem d_B = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, NULL, NULL);
    cl_mem d_C = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, NULL, NULL);

    // Copiar CPU -> GPU
    clEnqueueWriteBuffer(queue, d_A, CL_TRUE, 0, bytes, A_flat.data(), 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_B, CL_TRUE, 0, bytes, B_flat.data(), 0, NULL, NULL);

    // Compilar Kernel
    cl_program program = clCreateProgramWithSource(context, 1, (const char**)&kernelSource, NULL, &err);
    clBuildProgram(program, 0, NULL, NULL, NULL, NULL);
    cl_kernel kernel = clCreateKernel(program, "matrizMul", &err);

    // Argumentos
    int n_arg = N;
    clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_A);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_B);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_C);
    clSetKernelArg(kernel, 3, sizeof(int), &n_arg);

    // Executar
    size_t globalSize[2] = { N, N };
    clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, NULL, 0, NULL, NULL);
    clFinish(queue); // Espera a GPU acabar

    // Copiar GPU -> CPU
    clEnqueueReadBuffer(queue, d_C, CL_TRUE, 0, bytes, C_flat.data(), 0, NULL, NULL);

    // Limpar
    clReleaseMemObject(d_A); clReleaseMemObject(d_B); clReleaseMemObject(d_C);
    clReleaseProgram(program); clReleaseKernel(kernel);
    clReleaseCommandQueue(queue); clReleaseContext(context);
}

// =================================================================
// MAIN
// =================================================================
int main() {
    // Detectar nome da GPU para exibir
    char gpuName[128] = "Desconhecida";
    cl_platform_id plat;
    if (clGetPlatformIDs(1, &plat, NULL) == CL_SUCCESS) {
        cl_device_id dev;
        if (clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) == CL_SUCCESS) {
            clGetDeviceInfo(dev, CL_DEVICE_NAME, 128, gpuName, NULL);
        }
    }

    cout << "=========================================================" << endl;
    cout << " DESAFIO DE PERFORMANCE: MATRIZES (" << N << "x" << N << ")" << endl;
    cout << "=========================================================" << endl;
    cout << " CPU: " << omp_get_max_threads() << " threads disponiveis." << endl;
    cout << " GPU: " << gpuName << endl;
    cout << "---------------------------------------------------------" << endl;

    // Alocação de Memória
    cout << "-> Alocando e preenchendo matrizes na RAM... ";
    vector<vector<double>> A(N, vector<double>(N));
    vector<vector<double>> B(N, vector<double>(N));
    vector<vector<double>> C_seq(N, vector<double>(N)); // Resultado Sequencial
    vector<vector<double>> C_tmp(N, vector<double>(N)); // Resultado Paralelos

    inicializarMatriz(A);
    inicializarMatriz(B);

    // Preparar dados planos para GPU
    vector<double> A_flat(N * N), B_flat(N * N), C_gpu_flat(N * N);
    aplanarMatriz(A, A_flat);
    aplanarMatriz(B, B_flat);
    cout << "[OK]" << endl << endl;

    // ------------------------------------------------
    // 1. SEQUENCIAL
    // ------------------------------------------------
    cout << "[1/4] Rodando SEQUENCIAL (pode demorar)..." << endl;
    double start = omp_get_wtime();
    multiplicarSequencial(A, B, C_seq);
    double time_seq = omp_get_wtime() - start;
    cout << "      Concluido em: " << time_seq << " s" << endl;

    // ------------------------------------------------
    // 2. PARALELO NAIVE (SIMPLES)
    // ------------------------------------------------
    cout << "[2/4] Rodando PARALELO SIMPLES (Cache Miss)..." << endl;
    start = omp_get_wtime();
    multiplicarParalelaSimples(A, B, C_tmp);
    double time_naive = omp_get_wtime() - start;
    cout << "      Concluido em: " << time_naive << " s" << endl;

    // ------------------------------------------------
    // 3. PARALELO OTIMIZADO (TRANSPOSTA)
    // ------------------------------------------------
    cout << "[3/4] Rodando PARALELO OTIMIZADO (Cache Hit)..." << endl;
    start = omp_get_wtime();
    multiplicarParalelaOtimizada(A, B, C_tmp);
    double time_opt = omp_get_wtime() - start;
    cout << "      Concluido em: " << time_opt << " s" << endl;

    // ------------------------------------------------
    // 4. GPU (OPENCL)
    // ------------------------------------------------
    cout << "[4/4] Rodando na GPU (Inclui transferencia de dados)..." << endl;
    start = omp_get_wtime();
    multiplicarGPU_OpenCL(A_flat, B_flat, C_gpu_flat);
    double time_gpu = omp_get_wtime() - start;
    cout << "      Concluido em: " << time_gpu << " s" << endl;

    // ------------------------------------------------
    // RELATÓRIO FINAL
    // ------------------------------------------------
    double total_flops = 2.0 * N * N * N;
    auto calcGflops = [&](double t) { return (total_flops / t) / 1e9; };

    cout << endl;
    cout << "==========================================================================" << endl;
    cout << " CLASSIFICACAO FINAL (SPEEDUP)" << endl;
    cout << "==========================================================================" << endl;
    cout << left << setw(22) << "Metodo"
        << setw(15) << "Tempo (s)"
        << setw(15) << "GFLOPS"
        << setw(15) << "Speedup (vs Seq)" << endl;
    cout << "--------------------------------------------------------------------------" << endl;

    cout << left << setw(22) << "1. Sequencial (CPU)"
        << setw(15) << fixed << setprecision(4) << time_seq
        << setw(15) << fixed << setprecision(2) << calcGflops(time_seq)
        << setw(15) << "1.00x" << endl;

    cout << left << setw(22) << "2. Paralelo Naive"
        << setw(15) << time_naive
        << setw(15) << calcGflops(time_naive)
        << setw(15) << (time_seq / time_naive) << "x" << endl;

    cout << left << setw(22) << "3. Paralelo Otimizado"
        << setw(15) << time_opt
        << setw(15) << calcGflops(time_opt)
        << setw(15) << (time_seq / time_opt) << "x" << endl;

    cout << left << setw(22) << "4. GPU (RX 6750XT)"
        << setw(15) << time_gpu
        << setw(15) << calcGflops(time_gpu)
        << setw(15) << (time_seq / time_gpu) << "x" << endl;

    cout << "==========================================================================" << endl;

    // Validação Final
    double check = abs(C_seq[N / 2][N / 2] - C_gpu_flat[(N / 2) * N + (N / 2)]);
    if (check < 1e-5) cout << "[SUCESSO] Validacao Aprovada: GPU e CPU deram o mesmo resultado." << endl;
    else cout << "[ERRO] Validacao Falhou: Diferenca de " << check << endl;

    return 0;
}