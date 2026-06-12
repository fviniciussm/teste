function model = mlp_train(X, Y, varargin)
%MLP_TRAIN Treina um Perceptron Multicamadas (MLP) via backpropagation.
%
%   model = MLP_TRAIN(X, Y) treina uma MLP com os parametros padrao.
%   model = MLP_TRAIN(X, Y, 'Nome', Valor, ...) customiza o treinamento.
%
%   Nao requer nenhuma toolbox (apenas MATLAB base, R2016b+ ou GNU Octave).
%
%   Entradas:
%     X - matriz N x D (N amostras, D atributos)
%     Y - matriz N x K com os alvos:
%           * regressao            : valores continuos (K saidas)
%           * classif. binaria     : uma coluna com 0/1
%           * classif. multiclasse : codificacao one-hot (uma coluna por classe)
%
%   Pares Nome/Valor (padrao entre parenteses):
%     'HiddenSizes'  ([16])    vetor com o n. de neuronios de cada camada
%                              oculta, ex.: [32 16] = duas camadas ocultas
%     'Activation'   ('tanh')  ativacao das camadas ocultas:
%                              'sigmoid' | 'tanh' | 'relu'
%     'OutputType'   ('auto')  ativacao da camada de saida:
%                              'sigmoid' (binaria) | 'softmax' (multiclasse)
%                              | 'linear' (regressao) | 'auto' (detecta de Y)
%     'LearningRate' (0.05)    taxa de aprendizado do gradiente descendente
%     'Momentum'     (0.9)     coeficiente de momento
%     'Epochs'       (500)     numero de epocas de treinamento
%     'BatchSize'    (32)      tamanho do mini-lote
%     'L2'           (0)       coeficiente de regularizacao L2 (weight decay)
%     'Verbose'      (true)    exibe o progresso no console
%     'Seed'         ([])      semente do gerador aleatorio (reprodutibilidade)
%
%   Saida:
%     model - struct com os pesos, a configuracao da rede e o historico da
%             perda por epoca (model.lossHistory). Use MLP_PREDICT(model, X)
%             para fazer previsoes com a rede treinada.
%
%   Exemplo (problema XOR):
%     X = [0 0; 0 1; 1 0; 1 1];
%     Y = [0; 1; 1; 0];
%     model = mlp_train(X, Y, 'HiddenSizes', 8, 'Epochs', 2000);
%     mlp_predict(model, X)
%
%   Veja tambem: MLP_PREDICT, MLP_DEMO

% ------------------------- validacao e opcoes ---------------------------
assert(ismatrix(X) && ismatrix(Y) && size(X, 1) == size(Y, 1), ...
    'X e Y devem ser matrizes com o mesmo numero de linhas (amostras).');

opt = struct('HiddenSizes', 16, 'Activation', 'tanh', 'OutputType', 'auto', ...
             'LearningRate', 0.05, 'Momentum', 0.9, 'Epochs', 500, ...
             'BatchSize', 32, 'L2', 0, 'Verbose', true, 'Seed', []);
for i = 1:2:numel(varargin)
    nome = varargin{i};
    assert(ischar(nome) || isstring(nome), 'Esperado par Nome/Valor.');
    assert(isfield(opt, char(nome)), 'Parametro desconhecido: %s', char(nome));
    opt.(char(nome)) = varargin{i + 1};
end

if ~isempty(opt.Seed)
    rng(opt.Seed);
end

% Detecta automaticamente o tipo de saida a partir dos alvos
if strcmpi(opt.OutputType, 'auto')
    if all(Y(:) == 0 | Y(:) == 1)
        if size(Y, 2) > 1
            opt.OutputType = 'softmax';
        else
            opt.OutputType = 'sigmoid';
        end
    else
        opt.OutputType = 'linear';
    end
end

% ------------------- normalizacao dos atributos (z-score) ---------------
mu = mean(X, 1);
sg = std(X, 0, 1);
sg(sg == 0) = 1;                      % evita divisao por zero
Xn = (X - mu) ./ sg;

% ------------------------ inicializacao dos pesos -----------------------
N      = size(X, 1);
layers = [size(X, 2), opt.HiddenSizes(:)', size(Y, 2)];
L      = numel(layers) - 1;           % numero de camadas com pesos

W  = cell(L, 1); b  = cell(L, 1);     % pesos e vieses
vW = cell(L, 1); vb = cell(L, 1);     % velocidades (momento)
for l = 1:L
    if strcmpi(opt.Activation, 'relu')
        escala = sqrt(2 / layers(l)); % inicializacao de He
    else
        escala = sqrt(1 / layers(l)); % inicializacao de Xavier
    end
    W{l}  = randn(layers(l + 1), layers(l)) * escala;
    b{l}  = zeros(layers(l + 1), 1);
    vW{l} = zeros(size(W{l}));
    vb{l} = zeros(size(b{l}));
end

% --------------------------- laco de treinamento ------------------------
lote     = max(1, min(opt.BatchSize, N));
lossHist = zeros(opt.Epochs, 1);

for ep = 1:opt.Epochs
    ordem = randperm(N);              % embaralha as amostras a cada epoca

    for s = 1:lote:N
        idx = ordem(s:min(s + lote - 1, N));
        Xb  = Xn(idx, :)';            % colunas = amostras (D x m)
        Yb  = Y(idx, :)';             % (K x m)
        m   = numel(idx);

        % ---- propagacao direta (forward) ----
        A    = cell(L + 1, 1);
        Z    = cell(L, 1);
        A{1} = Xb;
        for l = 1:L - 1
            Z{l}     = W{l} * A{l} + b{l};
            A{l + 1} = ativacao(Z{l}, opt.Activation);
        end
        Z{L}     = W{L} * A{L} + b{L};
        A{L + 1} = ativacao_saida(Z{L}, opt.OutputType);

        % ---- retropropagacao (backward) ----
        % Para os pares canonicos (softmax+entropia cruzada, sigmoide+
        % entropia cruzada binaria, linear+MSE) o gradiente na saida e:
        delta = (A{L + 1} - Yb) / m;
        for l = L:-1:1
            dW = delta * A{l}' + opt.L2 * W{l};
            db = sum(delta, 2);
            if l > 1   % propaga o erro antes de atualizar W{l}
                delta = (W{l}' * delta) .* derivada(Z{l - 1}, A{l}, opt.Activation);
            end
            vW{l} = opt.Momentum * vW{l} - opt.LearningRate * dW;
            vb{l} = opt.Momentum * vb{l} - opt.LearningRate * db;
            W{l}  = W{l} + vW{l};
            b{l}  = b{l} + vb{l};
        end
    end

    % ---- perda da epoca (sobre todo o conjunto) ----
    Afull = Xn';
    for l = 1:L - 1
        Afull = ativacao(W{l} * Afull + b{l}, opt.Activation);
    end
    Yhat         = ativacao_saida(W{L} * Afull + b{L}, opt.OutputType);
    lossHist(ep) = perda(Yhat, Y', opt.OutputType);

    if opt.Verbose && (ep == 1 || mod(ep, max(1, round(opt.Epochs / 10))) == 0)
        fprintf('Epoca %5d/%d  -  perda: %.6f\n', ep, opt.Epochs, lossHist(ep));
    end
end

% ------------------------------ modelo final ----------------------------
model = struct();
model.W           = W;
model.b           = b;
model.mu          = mu;
model.sigma       = sg;
model.layers      = layers;
model.activation  = opt.Activation;
model.outputType  = opt.OutputType;
model.lossHistory = lossHist;
end

% ============================ funcoes locais =============================
function A = ativacao(Z, tipo)
%ATIVACAO Funcao de ativacao das camadas ocultas.
switch lower(tipo)
    case 'sigmoid', A = 1 ./ (1 + exp(-Z));
    case 'tanh',    A = tanh(Z);
    case 'relu',    A = max(Z, 0);
    otherwise, error('Ativacao desconhecida: %s', tipo);
end
end

function G = derivada(Z, A, tipo)
%DERIVADA Derivada da ativacao (usa a propria saida A quando possivel).
switch lower(tipo)
    case 'sigmoid', G = A .* (1 - A);
    case 'tanh',    G = 1 - A .^ 2;
    case 'relu',    G = double(Z > 0);
    otherwise, error('Ativacao desconhecida: %s', tipo);
end
end

function A = ativacao_saida(Z, tipo)
%ATIVACAO_SAIDA Funcao de ativacao da camada de saida.
switch lower(tipo)
    case 'sigmoid'
        A = 1 ./ (1 + exp(-Z));
    case 'softmax'
        E = exp(Z - max(Z, [], 1));   % estabilidade numerica
        A = E ./ sum(E, 1);
    case 'linear'
        A = Z;
    otherwise
        error('Tipo de saida desconhecido: %s', tipo);
end
end

function J = perda(Yhat, Y, tipo)
%PERDA Funcao de custo correspondente ao tipo de saida (Yhat, Y: K x N).
n = size(Y, 2);
switch lower(tipo)
    case 'softmax'   % entropia cruzada categorica
        J = -sum(sum(Y .* log(Yhat + eps))) / n;
    case 'sigmoid'   % entropia cruzada binaria
        J = -sum(sum(Y .* log(Yhat + eps) + (1 - Y) .* log(1 - Yhat + eps))) / n;
    case 'linear'    % erro quadratico medio
        J = 0.5 * sum(sum((Yhat - Y) .^ 2)) / n;
    otherwise
        error('Tipo de saida desconhecido: %s', tipo);
end
end
