#include <iostream>
#include <random>
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>  

class Matrix {
private:
  int rows;
  int cols;
  double** data;
public:

  Matrix(int r, int c) : rows{ r }, cols{ c } {
    data = new double* [rows];
    for (int i = 0; i < rows; i++)
      data[i] = new double[cols]();
  }

  Matrix(const Matrix& m) : rows{ m.rows }, cols{ m.cols }, data{ new double* [m.rows] } {
    for (int i = 0; i < rows; i++) {
      data[i] = new double[cols];
    }

    for (int i = 0; i < rows; i++)
      for (int j = 0; j < cols; j++)
        data[i][j] = m[i][j];
  }

  Matrix& operator=(const Matrix& m) {

    double** newData = new double* [m.rows];
    for (int i = 0; i < m.rows; i++) {
      newData[i] = new double[m.cols];
    }

    for (int i = 0; i < m.rows; i++)
      for (int j = 0; j < m.cols; j++)
        newData[i][j] = m.data[i][j];

    for (int i = 0; i < rows; i++)
      delete[] data[i];
    delete[] data;

    data = newData;
    rows = m.rows;
    cols = m.cols;

    return *this;
  }

  double* operator[](int i) {
    return data[i];
  }
  const double* operator[](int i) const {
    return data[i];
  }

  ~Matrix() {
    for (int i = 0; i < rows; i++)
      delete[] data[i];
    delete[] data;
  }

  Matrix& operator+=(const Matrix& m) {
    if (this->cols != m.cols || this->rows != m.rows)
      throw std::invalid_argument("dimension mismatch");

    for (int i = 0; i < this->rows; i++)
      for (int j = 0; j < this->cols; j++)
        this->data[i][j] += m.data[i][j];

    return *this;
  }

  Matrix& operator-=(const Matrix& m) {
    if (this->cols != m.cols || this->rows != m.rows)
      throw std::invalid_argument("dimension mismatch");

    for (int i = 0; i < this->rows; i++)
      for (int j = 0; j < this->cols; j++)
        this->data[i][j] -= m.data[i][j];

    return *this;
  }

  int numRows() const { return this->rows; }
  int numCols() const { return this->cols; }

  
  Matrix transpose() const {
    Matrix result(cols, rows);
    for (int i = 0; i < rows; i++)
      for (int j = 0; j < cols; j++)
        result.data[j][i] = data[i][j];   // (i, j) moves to (j, i)
    return result;
  }
};

Matrix stretch(int m) {
  Matrix stretch(1, m);
  for (int i = 0; i < m; i++)
    stretch[0][i] = 1;

  return stretch;
}

Matrix operator+(Matrix lhs, const Matrix& rhs) {
  lhs += rhs;
  return lhs;
}
Matrix operator+(double n, const Matrix& b) {
  Matrix result(b.numRows(), b.numCols());
  for (int i = 0; i < b.numRows(); i++)
    for (int j = 0; j < b.numCols(); j++)
      result[i][j] = n + b[i][j];
  return result;
}

Matrix operator-(Matrix lhs, const Matrix& rhs) {
  lhs -= rhs;
  return lhs;
}

Matrix operator*(const Matrix& a, const Matrix& b) {
  if (a.numCols() != b.numRows())
    throw std::invalid_argument("dimension mismatch");

  Matrix result(a.numRows(), b.numCols());   
  for (int i = 0; i < a.numRows(); i++)
    for (int j = 0; j < b.numCols(); j++)
      for (int k = 0; k < a.numCols(); k++)
        result[i][j] += a[i][k] * b[k][j];
  return result;
}
Matrix operator*(double n, const Matrix& b) {
  Matrix result(b.numRows(), b.numCols());
  for (int i = 0; i < b.numRows(); i++)
    for (int j = 0; j < b.numCols(); j++)
      result[i][j] = n * b[i][j];
  return result;
}

Matrix operator-(double n, const Matrix& b) {
  Matrix result(b.numRows(), b.numCols());
  for (int i = 0; i < b.numRows(); i++)
    for (int j = 0; j < b.numCols(); j++)
      result[i][j] = n - b[i][j];
  return result;
}

void fillRandom(Matrix& m, double lo, double hi) {
  static std::mt19937 gen{ std::random_device{}() };   // seeded once
  std::uniform_real_distribution<double> dist(lo, hi);

  for (int i = 0; i < m.numRows(); i++)
    for (int j = 0; j < m.numCols(); j++)
      m[i][j] = dist(gen);

  
}

Matrix sigmoid(const Matrix& m) {
  Matrix result(m.numRows(), m.numCols());
  for (int i = 0; i < m.numRows(); i++) {
    for (int j = 0; j < m.numCols(); j++) {
      result[i][j] = 1 / (1 + std::exp(-m[i][j]));
    }
  }
  return result;
}

Matrix sigmoid_derivative(const Matrix& m) {
  Matrix result(m.numRows(), m.numCols());
  for (int i = 0; i < m.numRows(); i++) {
    for (int j = 0; j < m.numCols(); j++) {
      result[i][j] = m[i][j] * (1.0 - m[i][j]);
    }
  }
  return result;
}

Matrix ReLU(const Matrix& m) {
  Matrix result(m.numRows(), m.numCols());
  for (int i = 0; i < m.numRows(); i++) {
    for (int j = 0; j < m.numCols(); j++) {
      result[i][j] = (m[i][j] >= 0) ? m[i][j] : 0;
    }
  }
  return result;
}
Matrix ReLU_derivative(const Matrix& m) {
  Matrix result(m.numRows(), m.numCols());
  for (int i = 0; i < m.numRows(); i++) {
    for (int j = 0; j < m.numCols(); j++) {
      result[i][j] = (m[i][j] > 0) ? 1 : 0;
    }
  }
  return result;
}

Matrix linear (const Matrix& m) {
  return m;
}
Matrix linear_derivative(const Matrix& m) {
  Matrix result(m.numRows(), m.numCols());
  for (int i = 0; i < m.numRows(); i++)
    for (int j = 0; j < m.numCols(); j++)
      result[i][j] = 1;           // derivative of identity is 1
  return result;
}
using ActFn = std::function<Matrix(const Matrix&)>;

const std::map<std::string, ActFn> activations = {
  { "relu", ReLU },
  { "sigmoid", sigmoid },
  { "linear", linear },
};
const std::map<std::string, ActFn> activation_derivatives = {
  { "relu", ReLU_derivative },
  { "sigmoid", sigmoid_derivative },
  { "linear", linear_derivative },
};

ActFn lookupActivation(const std::string& name) {
  auto it = activations.find(name);
  if (it == activations.end())
    throw std::invalid_argument("unknown activation: " + name);
  return it->second;
}

ActFn lookupActivationDerivative(const std::string& name) {
  auto it = activation_derivatives.find(name);
  if (it == activation_derivatives.end())
    throw std::invalid_argument("unknown activation derivative: " + name);
  return it->second;
}

class Layer {
public:
  int m;//batch size

  //current layer matrices
  Matrix b, w, z, a;
 
  //backprop matrices
  Matrix delta, dW, dB;

  // Adam state: first and second moments
  Matrix mW, vW, mB, vB;  

  //gets the layers activation
  ActFn activation;

  //gets the layers activation derivative
  ActFn activation_derivative;



  Layer(int batch, int inputs, int outputs, std::string actName) : m(batch), b(outputs, 1), w(outputs, inputs), z(outputs, batch), a(outputs, batch), delta(outputs, batch), dW(outputs, inputs), dB(outputs, 1), mW(outputs, inputs), vW(outputs, inputs), mB(outputs, 1), vB(outputs, 1), activation(lookupActivation(actName)), activation_derivative(lookupActivationDerivative(actName)) {
    fillRandom(w, -0.5, 0.5);
    fillRandom(b, -0.5, 0.5);
  
  }
};

Matrix hadamard(const Matrix& a, const Matrix& b) {
  if (a.numRows() != b.numRows() || a.numCols() != b.numCols())
    throw std::invalid_argument("dimension mismatch");
  Matrix r(a.numRows(), a.numCols());
  for (int i = 0; i < a.numRows(); i++)
    for (int j = 0; j < a.numCols(); j++)
      r[i][j] = a[i][j] * b[i][j];
  return r;
}


//recieves activations from previous layer
//calculates current layers activation
void forward(const Matrix& prev, Layer& curr) {
  curr.z = curr.w * prev;
  curr.z += curr.b * stretch(curr.m);
  curr.a = curr.activation(curr.z);
}
void forward_pass(const Matrix& x, std::vector<Layer>& layers) {
  forward(x, layers[0]);
  for (int i = 1; i < layers.size(); i++) {
    forward(layers[i-1].a, layers[i]);
  }
}

void backward_delta(Matrix& curr_delta, const Matrix& curr_activation_derivative, const Layer& next) {
 curr_delta = hadamard(next.w.transpose() * next.delta, curr_activation_derivative);
}

void backward_gradient(const Matrix& prev_act, Layer& curr_layer) {
  curr_layer.dW = curr_layer.delta * prev_act.transpose();
  for (int i = 0; i < curr_layer.dW.numRows(); i++)
    for (int j = 0; j < curr_layer.dW.numCols(); j++)
      curr_layer.dW[i][j] = curr_layer.dW[i][j] / (double) curr_layer.m;

  for (int i = 0; i < curr_layer.dB.numRows(); i++) {
    double sum = 0;
    for (int j = 0; j < curr_layer.m; j++)
      sum += curr_layer.delta[i][j];
    curr_layer.dB[i][0] = sum / curr_layer.m;   // mean over the batch
  }
}
void update(std::vector<Layer>& layers, double lr) {
  for (int i = 0; i < layers.size(); i++) {
    Layer& curr = layers[i];
    curr.w = curr.w - (lr * curr.dW);
    curr.b = curr.b - (lr * curr.dB);
  }
}
void adam_step(Matrix& param, const Matrix& grad, Matrix& m1, Matrix& m2,
  int t, double lr, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8) {
  for (int i = 0; i < param.numRows(); i++)
    for (int j = 0; j < param.numCols(); j++) {
      double g = grad[i][j];
      m1[i][j] = b1 * m1[i][j] + (1 - b1) * g;
      m2[i][j] = b2 * m2[i][j] + (1 - b2) * g * g;
      double mhat = m1[i][j] / (1 - std::pow(b1, t));   // bias correction
      double vhat = m2[i][j] / (1 - std::pow(b2, t));
      param[i][j] -= lr * mhat / (std::sqrt(vhat) + eps);
    }
}

void adam_update(std::vector<Layer>& layers, int t, double lr) {
  for (Layer& curr : layers) {
    adam_step(curr.w, curr.dW, curr.mW, curr.vW, t, lr);
    adam_step(curr.b, curr.dB, curr.mB, curr.vB, t, lr);
  }
}
void backward_pass(const Matrix& x, std::vector<Layer>& layers, const Matrix& y) {
  int L = layers.size();

  Layer& last = layers[L-1];
  last.delta = (last.a - y);
  //note we drop 2 as a multiplier as it is a constant multiplier
  last.delta = hadamard(last.delta, last.activation_derivative(last.a));
  backward_gradient((L >= 2) ? layers[L - 2].a : x, last);
  //if more than 2 layers, then prev act is from previous layer



  for (int i = L - 2; i >= 0; i--) {
    Layer& curr = layers[i];
    backward_delta(curr.delta, curr.activation_derivative(curr.a), layers[i + 1]);
    backward_gradient((i > 0) ? layers[i - 1].a : x, curr);
    //if layer 1, then prev activation is the input (x)
  }

  //update(layers, 0.15);
}



Matrix f(const Matrix& x) {
  Matrix result(x.numRows(), x.numCols());
  for (int i = 0; i < x.numRows(); i++)
    for (int j = 0; j < x.numCols(); j++)
      result[i][j] = -5.0 + 4.0 * x[i][j];
  return result;
}

void create_test(Matrix& x, Matrix& y, int m) {
  for (int i = 0; i < m; i++)
    x[0][i] = i;                    
  y = f(x);                         
}
void train_model(Matrix& x, const Matrix& y, std::vector<Layer>& layers, int epochs) {
  for (int i = 0; i < epochs; i++) {
    forward_pass(x, layers);
    backward_pass(x, layers, y);
    adam_update(layers, i + 1, 0.01);
  }
  std::cout << "\nOutput activations on training set:\n";
  for (int i = 0; i < layers[layers.size() - 1].a.numRows(); i++) {
    for (int j = 0; j < layers[layers.size() - 1].a.numCols(); j++) {
      std::cout << layers[layers.size() - 1].a[i][j] << " ";
    }
    std::cout << std::endl;
  }
  std::cout << "\nTargets for training set:\n";
  for (int i = 0; i < layers[layers.size() - 1].a.numCols(); i++)
    std::cout << y[0][i] << " ";
}
void test_model(const Matrix& x_test, const Matrix& y_test, std::vector<Layer>& layers, int m) {
  forward_pass(x_test, layers);

  std::cout << "\nOutput activations on test set:\n";
  for (int i = 0; i < layers[layers.size() - 1].a.numRows(); i++) {
    for (int j = 0; j < layers[layers.size() - 1].a.numCols(); j++) {
      std::cout << layers[layers.size() - 1].a[i][j] << " ";
    }
    std::cout << std::endl;
  }

  std::cout << "\nTargets for test set:\n";
  for (int i = 0; i < m; i++)
    std::cout << y_test[0][i] << " ";
}



int main() {
  int m = 8;

  Matrix x(1, m);
  Matrix y(1, m);

  create_test(x, y, m);
  std::vector<Layer> layers;
  layers.push_back(Layer(m, 1, 2, "sigmoid"));
  layers.push_back(Layer(m, 2, 2, "sigmoid"));
  layers.push_back(Layer(m, 2, 2, "sigmoid"));
  layers.push_back(Layer(m, 2, 1, "linear"));


  

  train_model(x, y, layers, 100000);


  Matrix x_test(1, m);
  Matrix y_test(1, m);
  int k = -1;
  for (int i = 0; i < m; i++) {
    x_test[0][i] = k;
    k++;
  }
  y_test = f(x_test);

  
  test_model(x_test, y_test, layers, m);


  return 0;
}


