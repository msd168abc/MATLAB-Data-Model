%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(15);

% 导入数据
data = xlsread('环锭纺纱数据3.xlsx');

% 划分训练集/测试集
features = data(:, 1:end-3);   
labels = data(:, end-2:end);
num_samples = size(features, 1); 
num_train = round(0.98 * num_samples);

% 随机抽取训练集
idx = randperm(num_samples, num_train);
in_train = features(idx, :);
out_train = labels(idx, :);

% 余下补集作为测试集
idx_test = setdiff(1:num_samples, idx);
in_test = features(idx_test, :);  
out_test = labels(idx_test, :);

% 数据标准化
[input_train, ps] = mapminmax(in_train', 0,1);
input_test = mapminmax('apply',in_test', ps);

out_train1 = out_train(:,1); % 条干CV指标
[output_train1, ps1] = mapminmax(out_train1', 0,1);
out_test1 = out_test(:,1);
output_test1 = mapminmax('apply', out_test1', ps1);

out_train2 = out_train(:,2); % 单强CV指标
[output_train2, ps2] = mapminmax(out_train2', 0,1);
out_test2 = out_test(:,2);
output_test2 = mapminmax('apply', out_test2', ps2);

out_train3 = out_train(:,3); % 断裂强度指标
[output_train3, ps3] = mapminmax(out_train3', 0,1);
out_test3 = out_test(:,3);
output_test3 = mapminmax('apply', out_test3', ps3);

output_train = [output_train1; output_train2; output_train3];

%% CNN预测
% CNN数据准备
features_train = input_train(1:14, :); % 原棉纤维特征
features_test = input_test(1:14, :);

process_params_train = input_train(15:19, :); % 工序工艺参数
process_params_test = input_test(15:19, :);

% 数据转换成4D张量格式 - 特征数，长度，宽度，训练/测试样本数
features_input_train_D = double(reshape(features_train, size(features_train, 1), 1, 1,...
    size(features_train, 2)));
features_input_test_D  = double(reshape(features_test, size(features_test, 1), 1, 1,...
    size(features_test, 2)));

% 搭建CNN网络
cnn_layers = [
    imageInputLayer([size(features_train, 1) 1 1],'Name','input')

    convolution2dLayer([3  1], 8, 'Name','conv1','Padding','same')
    batchNormalizationLayer('Name','batchnorm')
    reluLayer('Name','relu1')
    maxPooling2dLayer([3 1],'Stride', 2)
    
    fullyConnectedLayer(15,'Name','hidden_fc')
    reluLayer('Name','relu4')
    fullyConnectedLayer(size(output_train, 1),'Name','fc')
    regressionLayer('Name','regressionoutput')
    ];

disp('CNN网络层信息:')
disp(cnn_layers)
analyzeNetwork(cnn_layers)

% 训练CNN网络
cnn_net = trainNetwork(features_input_train_D, output_train', cnn_layers,...
    trainingOptions('adam', 'MiniBatchSize', 128,'MaxEpochs', 100,...
    'InitialLearnRate', 0.01,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor' , 0.2,'LearnRateDropPeriod', 50,...
    'L2Regularization', 0.001, 'GradientThreshold', 1,...
    'Plots','training-progress','Verbose',false));

% CNN预测
cnn_pred = predict(cnn_net,features_input_test_D);
CNN_pred1 = mapminmax('reverse', cnn_pred(:,1), ps1);
CNN_pred2 = mapminmax('reverse', cnn_pred(:,2), ps2);
CNN_pred3 = mapminmax('reverse', cnn_pred(:,3), ps3);

% 打印预测误差
CNN_rmse = sqrt(mean((out_test1 - CNN_pred1).^2));
disp(['CNN根均方误差(RMSE)：', num2str(CNN_rmse)]);
CNN_mae = mean(abs(out_test1 - CNN_pred1));
disp(['CNN平均绝对误差（MAE）：',num2str(CNN_mae)])
CNN_mre = mean(abs((out_test1 - CNN_pred1)./out_test1));
disp(['CNN平均相对误差（MRE）：',num2str(CNN_mre*100),'%'])
CNN_error1 = abs((CNN_pred1 - out_test1)./out_test1);
CNN_corr_coefficient = corrcoef(out_test1, CNN_pred1);
CNN_r = CNN_corr_coefficient(1, 2);
disp(['CNN相关系数（r）：', num2str(CNN_r)]);

CNN_rmse = sqrt(mean((out_test2 - CNN_pred2).^2));
disp(['CNN根均方误差(RMSE)：', num2str(CNN_rmse)]);
CNN_mae = mean(abs(out_test2 - CNN_pred2));
disp(['CNN平均绝对误差（MAE）：',num2str(CNN_mae)])
CNN_mre = mean(abs((out_test2 - CNN_pred2)./out_test2));
disp(['CNN平均相对误差（MRE）：',num2str(CNN_mre*100),'%'])
CNN_error2 = abs((CNN_pred2 - out_test2)./out_test2);
CNN_corr_coefficient = corrcoef(out_test2, CNN_pred2);
CNN_r = CNN_corr_coefficient(1, 2);
disp(['CNN相关系数（r）：', num2str(CNN_r)]);

CNN_rmse = sqrt(mean((out_test3 - CNN_pred3).^2));
disp(['CNN根均方误差(RMSE)：', num2str(CNN_rmse)]);
CNN_mae = mean(abs(out_test3 - CNN_pred3));
disp(['CNN平均绝对误差（MAE）：',num2str(CNN_mae)])
CNN_mre = mean(abs((out_test3 - CNN_pred3)./out_test3));
disp(['CNN平均相对误差（MRE）：',num2str(CNN_mre*100),'%'])
CNN_error3 = abs((CNN_pred3 - out_test3)./out_test3);
CNN_corr_coefficient = corrcoef(out_test3, CNN_pred3);
CNN_r = CNN_corr_coefficient(1, 2);
disp(['CNN相关系数（r）：', num2str(CNN_r)]);

% 提取CNN特征
featureLayer = numel(cnn_net.Layers)-2;
disp(['提取的CNN特征层: ', num2str(featureLayer)])
best_features_train = activations(cnn_net, features_input_train_D, featureLayer, 'OutputAs', 'rows');
best_features_test = activations(cnn_net, features_input_test_D, featureLayer, 'OutputAs', 'rows');
best_features_train = double(best_features_train)';
best_features_test = double(best_features_test)';

%% BP预测
% 数据准备
combined_input_train = cat(1, best_features_train, process_params_train);
combined_input_test = cat(1, best_features_test, process_params_test);
num_features = numel(combined_input_train(:,1)); % 输入特征维度
num_labels = size(output_train, 1); % 输出标签维度

% 节点个数
inputnum = num_features;
hiddennum = 6;
outputnum = num_labels;

% 创建BP神经网络
bp_net = newff(combined_input_train, output_train, hiddennum,{'tansig', 'purelin'},'trainlm');

% 设置训练参数
bp_net.trainParam.epochs = 100; % 训练步数
bp_net.trainParam.lr = 0.1; % 学习率
bp_net.trainParam.goal = 0.001; % 训练目标

% 网络训练
bp_net = train(bp_net, combined_input_train, output_train);

% BP预测
bp_pred = sim(bp_net, combined_input_test);
BP_pred1 = mapminmax('reverse', bp_pred(1,:)', ps1);
BP_pred2 = mapminmax('reverse', bp_pred(2,:)', ps2);
BP_pred3 = mapminmax('reverse', bp_pred(3,:)', ps3);

% 打印预测误差
BP_rmse = sqrt(mean((out_test1 - BP_pred1).^2));
disp(['CNN-BP均方根误差(RMSE)：', num2str(BP_rmse)]);
BP_mae = mean(abs(out_test1 - BP_pred1));
disp(['CNN-BP平均绝对误差（MAE）：',num2str(BP_mae)])
BP_mape = mean(abs((out_test1 - BP_pred1)./out_test1));
disp(['CNN-BP平均相对误差（MRE）：',num2str(BP_mape*100),'%'])
BP_error = abs((BP_pred1 - out_test1)./out_test1);
BP_corr_coefficient = corrcoef(out_test1, BP_pred1);
BP_r = BP_corr_coefficient(1, 2);
disp(['CNN-BP相关系数（r）：', num2str(BP_r)]);

BP_rmse = sqrt(mean((out_test2 - BP_pred2).^2));
disp(['CNN-BP均方根误差(RMSE)：', num2str(BP_rmse)]);
BP_mae = mean(abs(out_test2 - BP_pred2));
disp(['CNN-BP平均绝对误差（MAE）：',num2str(BP_mae)])
BP_mape = mean(abs((out_test2 - BP_pred2)./out_test2));
disp(['CNN-BP平均相对误差（MRE）：',num2str(BP_mape*100),'%'])
BP_error = abs((BP_pred2 - out_test2)./out_test2);
BP_corr_coefficient = corrcoef(out_test2, BP_pred2);
BP_r = BP_corr_coefficient(1, 2);
disp(['CNN-BP相关系数（r）：', num2str(BP_r)]);

BP_rmse = sqrt(mean((out_test3 - BP_pred3).^2));
disp(['CNN-BP均方根误差(RMSE)：', num2str(BP_rmse)]);
BP_mae = mean(abs(out_test3 - BP_pred3));
disp(['CNN-BP平均绝对误差（MAE）：',num2str(BP_mae)])
BP_mape = mean(abs((out_test3 - BP_pred3)./out_test3));
disp(['CNN-BP平均相对误差（MRE）：',num2str(BP_mape*100),'%'])
BP_error = abs((BP_pred3 - out_test3)./out_test3);
BP_corr_coefficient = corrcoef(out_test3, BP_pred3);
BP_r = BP_corr_coefficient(1, 2);
disp(['CNN-BP相关系数（r）：', num2str(BP_r)]);

%% 结果可视化
% % 绘制预测值图像
% figure;
% subplot(2,1,1);
% combined_actual = [out_train; out_test]; % 将实际值连起来
% start_idx = length(out_train) + 1; % 设置放大的起始索引
% end_idx = length(combined_actual); % 设置放大的结束索引
% plot(start_idx:end_idx, out_test, '-', 'LineWidth', 0.8);
% hold on;
% plot(start_idx:end_idx, CNN_pred, 'g-o', 'LineWidth', 0.8);
% plot(start_idx:end_idx, BP_pred, 'm-^', 'LineWidth', 0.8);
% grid on;
% legend('测试集实际值', 'CNN预测值','CNN-BP预测值');
% xlabel('样本编号');
% ylabel('条干CV');
% box on; % 显示所有边框
% set(gca, 'box', 'off'); % 关闭图形区域边框
% grid off; % 去掉背景网格线
% axis normal;
% 
% % 绘制预测误差图
% subplot(2,1,2);
% stem(out_test - CNN_pred, 'g-o', 'LineWidth', 0.8);
% hold on;
% stem(out_test - BP_pred, 'm-^', 'LineWidth', 0.8);
% legend('CNN预测误差','CNN-BP预测误差');
% xlabel('样本编号');
% ylabel('Error');
% box on; % 显示所有边框
% set(gca, 'box', 'off'); % 关闭图形区域边框
% grid off; % 去掉背景网格线
% axis normal;
