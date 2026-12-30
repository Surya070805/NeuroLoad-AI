import { describe, expect, it } from 'vitest';
import { formatCount, modelNames, percent } from './dashboardLabels';

describe('dashboardLabels', () => {
  it('formats percentages to one decimal place', () => {
    expect(percent(0)).toBe('0.0%');
    expect(percent(0.797)).toBe('79.7%');
    expect(percent(1)).toBe('100.0%');
  });

  it('formats integer counts with thousands separators', () => {
    expect(formatCount(594)).toBe('594');
    expect(formatCount(28512)).toBe('28,512');
  });

  it('maps all core classical and deep learning model keys', () => {
    for (const key of [
      'dummy',
      'logistic_regression',
      'random_forest',
      'rbf_svm',
      'hist_gradient_boosting',
      '1d_cnn',
      'eegnet',
      'lstm',
    ]) {
      expect(modelNames[key]).toBeTruthy();
    }
  });
});
