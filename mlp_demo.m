%MLP_DEMO Demonstracao das funcoes MLP_TRAIN e MLP_PREDICT.
%
%   Executa tres exemplos classicos:
%     1) Problema XOR (classificacao binaria)
%     2) Espirais entrelacadas com 3 classes (classificacao multiclasse,
%        com grafico da fronteira de decisao e da curva de perda)
%     3) Regressao de uma funcao senoidal com ruido
%
%   Basta executar:  mlp_demo
%
%   Veja tambem: MLP_TRAIN, MLP_PREDICT

clear; clc; close all;

%% ------------------- Demo 1: XOR (classificacao binaria) ----------------
fprintf('=== Demo 1: problema XOR ===\n');
X = [0 0; 0 1; 1 0; 1 1];
Y = [0; 1; 1; 0];

model = mlp_train(X, Y, 'HiddenSizes', 8, 'Epochs', 2000, ...
                  'LearningRate', 0.1, 'BatchSize', 4, ...
                  'Seed', 1, 'Verbose', false);

[Yhat, classe] = mlp_predict(model, X);
for i = 1:size(X, 1)
    fprintf('  entrada [%g %g] -> saida %.3f (classe %d, esperado %d)\n', ...
        X(i, 1), X(i, 2), Yhat(i), classe(i), Y(i));
end
fprintf('  Acuracia: %.0f%%\n', 100 * mean(classe == Y));

%% --------- Demo 2: espirais com 3 classes (multiclasse + grafico) -------
fprintf('\n=== Demo 2: espirais entrelacadas (3 classes) ===\n');
rng(42);
nPorClasse = 150;
K = 3;
X = []; rotulo = [];
for k = 1:K
    r = linspace(0.05, 1, nPorClasse)';
    t = linspace((k - 1) * 4, k * 4, nPorClasse)' + 0.20 * randn(nPorClasse, 1);
    X = [X; r .* sin(t), r .* cos(t)];               %#ok<AGROW>
    rotulo = [rotulo; k * ones(nPorClasse, 1)];      %#ok<AGROW>
end
% Codificacao one-hot dos rotulos
Y = zeros(numel(rotulo), K);
Y(sub2ind(size(Y), (1:numel(rotulo))', rotulo)) = 1;

model = mlp_train(X, Y, 'HiddenSizes', [32 16], 'Activation', 'tanh', ...
                  'Epochs', 600, 'LearningRate', 0.05, 'BatchSize', 32, ...
                  'Seed', 2, 'Verbose', true);

[~, pred] = mlp_predict(model, X);
fprintf('  Acuracia no treinamento: %.1f%%\n', 100 * mean(pred == rotulo));

% Fronteira de decisao sobre uma grade de pontos
[xx, yy] = meshgrid(linspace(min(X(:, 1)) - 0.2, max(X(:, 1)) + 0.2, 200), ...
                    linspace(min(X(:, 2)) - 0.2, max(X(:, 2)) + 0.2, 200));
[~, predGrade] = mlp_predict(model, [xx(:), yy(:)]);

figure('Name', 'Demo 2: classificacao multiclasse');
subplot(1, 2, 1);
contourf(xx, yy, reshape(predGrade, size(xx)), K, 'LineStyle', 'none');
colormap(0.55 + 0.45 * lines(K));    % tons claros para o fundo
hold on;
cores = lines(K);
for k = 1:K
    plot(X(rotulo == k, 1), X(rotulo == k, 2), 'o', ...
        'MarkerFaceColor', cores(k, :), 'MarkerEdgeColor', 'k', 'MarkerSize', 4);
end
axis equal tight;
title('Fronteira de decisao');
xlabel('x_1'); ylabel('x_2');

subplot(1, 2, 2);
plot(model.lossHistory, 'LineWidth', 1.5);
grid on;
title('Curva de aprendizado');
xlabel('Epoca'); ylabel('Entropia cruzada');

%% ----------------- Demo 3: regressao de funcao senoidal -----------------
fprintf('\n=== Demo 3: regressao de sen(x) com ruido ===\n');
rng(7);
x = linspace(-2 * pi, 2 * pi, 400)';
y = sin(x) + 0.10 * randn(size(x));

model = mlp_train(x, y, 'HiddenSizes', [32 32], 'Activation', 'tanh', ...
                  'OutputType', 'linear', 'Epochs', 1500, ...
                  'LearningRate', 0.01, 'BatchSize', 32, ...
                  'Seed', 3, 'Verbose', false);

yhat = mlp_predict(model, x);
rmse = sqrt(mean((yhat - y) .^ 2));
fprintf('  RMSE no treinamento: %.4f (ruido injetado: 0.10)\n', rmse);

figure('Name', 'Demo 3: regressao');
plot(x, y, '.', 'Color', [0.6 0.6 0.6]); hold on;
plot(x, sin(x), 'k--', 'LineWidth', 1.2);
plot(x, yhat, 'r-', 'LineWidth', 1.8);
grid on;
legend('dados com ruido', 'funcao real sen(x)', 'previsao da MLP', ...
       'Location', 'best');
title('Regressao com MLP');
xlabel('x'); ylabel('y');

fprintf('\nDemonstracao concluida.\n');
