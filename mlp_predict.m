function [Yhat, classes] = mlp_predict(model, X)
%MLP_PREDICT Propagacao direta de uma MLP treinada com MLP_TRAIN.
%
%   Yhat = MLP_PREDICT(model, X) retorna as saidas da rede (matriz N x K)
%   para as N amostras nas linhas de X.
%
%   [Yhat, classes] = MLP_PREDICT(model, X) retorna tambem o rotulo
%   previsto para problemas de classificacao:
%     * saida 'softmax' : indice da classe de maior probabilidade (argmax)
%     * saida 'sigmoid' : 0/1 usando limiar de 0.5
%     * saida 'linear'  : copia de Yhat (regressao nao tem classes)
%
%   Veja tambem: MLP_TRAIN, MLP_DEMO

assert(size(X, 2) == model.layers(1), ...
    'X deve ter %d colunas (atributos), recebeu %d.', model.layers(1), size(X, 2));

% Normaliza com as estatisticas aprendidas no treinamento
A = ((X - model.mu) ./ model.sigma)';

L = numel(model.W);
for l = 1:L - 1
    A = ativacao(model.W{l} * A + model.b{l}, model.activation);
end
Z    = model.W{L} * A + model.b{L};
Yhat = ativacao_saida(Z, model.outputType)';

if nargout > 1
    switch lower(model.outputType)
        case 'softmax'
            [~, classes] = max(Yhat, [], 2);
        case 'sigmoid'
            classes = double(Yhat >= 0.5);
        otherwise
            classes = Yhat;
    end
end
end

% ============================ funcoes locais =============================
function A = ativacao(Z, tipo)
switch lower(tipo)
    case 'sigmoid', A = 1 ./ (1 + exp(-Z));
    case 'tanh',    A = tanh(Z);
    case 'relu',    A = max(Z, 0);
    otherwise, error('Ativacao desconhecida: %s', tipo);
end
end

function A = ativacao_saida(Z, tipo)
switch lower(tipo)
    case 'sigmoid'
        A = 1 ./ (1 + exp(-Z));
    case 'softmax'
        E = exp(Z - max(Z, [], 1));
        A = E ./ sum(E, 1);
    case 'linear'
        A = Z;
    otherwise
        error('Tipo de saida desconhecido: %s', tipo);
end
end
