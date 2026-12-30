export const modelNames: Record<string, string> = {
  dummy: 'Majority class',
  logistic_regression: 'Logistic regression',
  random_forest: 'Random Forest',
  rbf_svm: 'RBF SVM',
  hist_gradient_boosting: 'Histogram gradient boosting',
  logistic_regression_tuned: 'Tuned logistic regression',
  random_forest_tuned: 'Tuned Random Forest',
  rbf_svm_tuned: 'Tuned RBF SVM',
  hist_gradient_boosting_tuned: 'Tuned histogram gradient boosting',
  '1d_cnn': '1D-CNN',
  eegnet: 'EEGNet',
  lstm: 'LSTM',
};

export const percent = (value: number) => `${(100 * value).toFixed(1)}%`;
export const formatCount = (value: number) => value.toLocaleString('en-US');
