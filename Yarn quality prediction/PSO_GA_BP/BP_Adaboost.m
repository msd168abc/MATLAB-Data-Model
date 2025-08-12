%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(83);

% 导入数据
orig_data = xlsread('条干CV.xlsx');

% 标准化
[data,~] = mapminmax(orig_data', 0,1);
data = data';

% 绝对值矩阵最大值/最小值
abs_data = abs(data(:, 1:end-1)-data(:, end));
d_max = max(max(abs_data));
d_min = min(min(abs_data));

a = 0.5; % 分辨系数 

% 计算原棉指标关联系数/关联度
laimte = (d_min + a * d_max)./(abs_data + a * d_max);
grey_gamma = mean(laimte);

% 筛选原棉指标序列号
grey_gamma_threshold = 0.65;
[~, idx] = sort(grey_gamma,'descend'); 
selected_idx = idx(grey_gamma(idx) > grey_gamma_threshold);

% 经筛选后orig_data降序排列
data1 = orig_data(:, end); 
for i = length(selected_idx): -1: 1
    data1 = [orig_data(:, selected_idx(i)), data1];  % 最后一列为标签
end

% 划分训练集/测试集
features = data1(:, 1:end-1);   
labels = data1(:, end); % 最后一列为标签
num_samples = size(features, 1); 
num_train = round(0.8 * num_samples);

% 随机抽取训练集
idx = randperm(num_samples, num_train);
in_train = features(idx, :);
out_train = labels(idx, :);

% 余下补集作为测试集
idx_test = setdiff(1:num_samples, idx);
in_test = features(idx_test, :);  
out_test = labels(idx_test, :);

% 数据标准化
[input_train, ps1] = mapminmax(in_train', 0,1);
input_test = mapminmax('apply',in_test', ps1);

[output_train, ps2] = mapminmax(out_train', 0,1);
output_test = mapminmax('apply', out_test', ps2);

%% 样本权重初始化
[mm, nn] = size(input_train);
D(1, :) = ones(1, nn)/nn;

%% 弱预测器
K = 8;
for i = 1:K
    % 节点个数
    inputnum = size(input_train,1);
    hiddennum = 6;
    outputnum = 1;
    
    % 创建BP弱预测器
    net = newff(input_train, output_train, hiddennum,{'tansig', 'purelin'},'trainlm');
    
    % 设置训练参数
    net.trainParam.epochs = 100;
    net.trainParam.lr = 0.1;
    net.trainParam.goal = 0.001;
    
    % 弱预测器训练
    net = train(net, input_train, output_train);
    
    % 训练集预测
    Predice_1 = sim(net, input_train);
    predict_1 = mapminmax('reverse', Predice_1, ps2);
    
    % 训练预测误差
    train_error(i,:) = output_train - predict_1;
    
    % 测试集预测
    Predict_2 = sim(net, input_test);
    predict_2(i, :) = mapminmax('reverse', Predict_2, ps2);
    
    % 调整样本权重
    Error(i) = 0;
    for j = 1:nn
        if abs(train_error(i,j)) > 0.2 % 较大误差
            Error(i) = Error(i) + D(i,j);
            D(i+1,j) = D(i,j) * 1.1;
        else
            D(i+1,j) = D(i,j);
        end
    end
    
    % 计算弱预测器权重
    at(i) = 0.5 / exp(abs(Error(i)));
    
    % D值归一化
    D(i+1, :) = D(i+1, :) / sum(D(i+1, :));
end

%% 强预测器预测
at = at / sum(at);
predict2_str = at * predict_2;

% 计算预测误差
rmse = sqrt(mean((out_test' - predict2_str).^2));

mae = mean(abs(out_test' - predict2_str));

mape = mean(abs((out_test' - predict2_str)./ out_test'));

corr_coefficient = corrcoef(out_test', predict2_str);
r = corr_coefficient(1, 2);

%% 结果可视化
figure;
for i=1:K
error1(i,:) = predict_2(i,:) - out_test';
end
plot(mean(abs(error1)),'-or');
hold on;
error = out_test' - predict2_str;
plot(abs(error),'-*');
xlabel('样本数量')
ylabel('绝对误差')
legend('强预测器','弱预测器')

figure;
plot(1:length(out_test), out_test,'-','LineWidth',1.2);
hold on;
plot(1:length(predict2_str), predict2_str,'-^','LineWidth',1.2);
xlabel('样本数量');
ylabel('条干CV');
legend('实际值','强预测器预测值')
