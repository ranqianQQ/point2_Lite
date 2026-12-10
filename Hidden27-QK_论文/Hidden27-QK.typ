#let ink = rgb("#152f43")
#let sea = rgb("#006b64")
#let muted = rgb("#425a6a")
#let rule = rgb("#afc3cc")
#let sans = ("Microsoft YaHei", "SimHei")
#let title-cn = "融合多跳属性与图元轨道关系的节点分类方法"
#set document(title: title-cn, keywords: ("图元轨道", "节点分类", "多跳传播", "Hidden27-QK"))
#set page(paper:"a4",margin:(top:22mm, bottom:21mm, x:22mm),
 header: context [#set text(size:8.4pt,fill:muted)
 #text(weight:"bold")[Hidden27-QK] #h(1fr) #title-cn
 #v(-4pt)#line(length:100%,stroke:0.55pt+rule)],
 footer: context [#line(length:100%,stroke:0.45pt+rule)#v(-4pt)
 #text(size:8.4pt, fill:muted)[图学习与节点分类　/　研究稿 #h(1fr) #counter(page).display("1")　/　#counter(page).final().first()]])
#set text(font:("Libertinus Serif","SimSun","Microsoft YaHei"),size:12pt,lang:"zh",fill:ink)
#set par(leading:0.96em,justify:true,spacing:0.92em,first-line-indent:(amount:2em,all:true))
#set heading(numbering:"1.1")
#show heading: it => {
  set par(first-line-indent:0pt)
  block(above:if it.level==1 {15pt} else {11pt},below:8pt,sticky:true)[
    #text(font:sans,weight:"bold",size:if it.level==1 {16pt} else {12.2pt},fill:if it.level==1 {ink} else {sea})[#if it.numbering != none {counter(heading).display(it.numbering); h(0.6em)}#it.body]]
}
#set math.equation(numbering:"(1)")
#show math.equation.where(block:true): set block(above:8pt,below:8pt)
#show link: set text(fill:sea)
#let small(body) = block(above:5pt,below:7pt)[#set par(first-line-indent:0pt,leading:0.57em)
#text(size:9.2pt,fill:muted)[#body]]
#let cap(s) = block(above:7pt,below:6pt,sticky:true)[#set par(first-line-indent:0pt)
#align(center,text(font:sans,size:9.6pt,weight:"bold",s))]
#let tab(widths, ..cells) = {
 set text(size:9.8pt)
 set par(first-line-indent:0pt,leading:0.45em)
 table(columns:widths,align:(x,y)=>if x==0 {left+horizon} else {center+horizon},
 stroke:none, fill:(x,y)=>if y==0 {rgb("#dceeea")} else if calc.odd(y) {white} else {rgb("#f1f5f7")},
 inset:(x:4pt,y:5.2pt),table.hline(stroke:0.8pt+sea),..cells,table.hline(stroke:0.5pt+rule))
}
#let note(label,body)=block(width:100%,fill:rgb("#eef5f6"),stroke:(left:2pt+sea),inset:10pt,above:10pt,below:8pt)[
 #set par(first-line-indent:0pt,leading:0.61em)
 #text(font:sans,size:10pt,weight:"bold",fill:sea)[#label]#h(0.74em)#text(size:10pt)[#body]]
#let pic(file,body)=block(breakable:false)[
 #set par(first-line-indent:0pt)
 #image("figures/"+file+".svg",width:100%)
 #small(body)]
#align(center)[
 #set par(first-line-indent:0pt)
 #v(8mm)
 #text(font:sans,size:20.5pt,weight:"bold")[#title-cn]
 #v(4pt)
 #text(size:15.2pt,weight:"bold",fill:sea,lang:"en")[Node Classification by Fusing Multi-Hop Attributes \ and Graphlet Orbit Relations]
 #v(15pt)
]
#block[
#set par(first-line-indent:0pt)
#text(font:sans,weight:"bold",fill:sea)[摘　要]　与目标距离相同的节点可能承担不同的局部角色。例如，两个邻居中，一个与中心节点共同处在三角形内，另一个只与中心节点相连。按跳数聚合属性时，这一差别可能在求和中消失。本文提出 Hidden27-QK，将传播步数和图元内的节点角色作为两个聚合维度。主干对从零跳到第 $K$ 跳的属性分别变换，由节点自身决定各跳权重。辅助分支复用首层零跳表示，沿 27 种有序轨道关系传递消息，在有效关系内计算加性注意力，再以逐维门控残差修正首层输出。本文给出一个正则图构造，证明在任意多跳属性聚合均相同的情形下，关系掩码仍可提供区分信息。在 Roman-Empire、Chameleon 和 Squirrel 上，逐图选参后的模型平均准确率分别为 89.61%、48.54% 和 44.16%，均高于同批主干。上述结果来自探索性搜索，关系加权的独立贡献仍需进一步检验。

#text(font:sans,weight:"bold",fill:sea)[关键词]　节点分类　多跳传播　图元轨道　关系注意力　异配图
#v(4pt)
#line(length:100%,stroke:0.5pt+rule)
#v(3pt)
#block[
#set text(lang:"en",size:12.1pt)
#set par(leading:0.79em)
#text(fill:sea,weight:"bold")[Abstract]　Neighbors at the same distance from a target node can play different local roles. One neighbor may close a triangle with the target, while another belongs only to an open path. Aggregation by hop can obscure this distinction. We introduce Hidden27-QK, a node classifier that separates propagation scale from the roles of node pairs in induced graphlets. The backbone transforms each hop independently and learns node-specific weights over hops zero through $K$. An auxiliary branch reuses the first block’s zero-hop representation, propagates it along 27 ordered orbit relations, and applies additive attention over the relations present at each node. A channel-wise gate injects the resulting correction into the first block. We construct two regular graphs on which all attribute diffusion channels coincide, yet their orbit masks permit distinct representations. Across ten splits, configurations selected per dataset attain mean accuracies of 89.61%, 48.54%, and 44.16% on Roman-Empire, Chameleon, and Squirrel, respectively. These exploratory results exceed those of the corresponding backbones. The contribution of learned relation weights remains an open question.

#text(fill:sea,weight:"bold")[Keywords]　node classification, multi-hop propagation, graphlet orbits, relation attention, heterophily
]]
#pagebreak()
= 引言

在一个表示词语相邻关系的图中，某个词可能同时出现在固定搭配和多种可替换的上下文中。前一类上下文中的词还可能彼此相连，后一类上下文则只通过中心词发生联系。若把所有相邻词的向量加权求和，分类器能看到周围出现了什么，却很难从和向量中还原哪些词共同出现。这个例子引出一个与传播距离有关、又无法单靠距离回答的问题。*当两个节点离目标同样近时，模型怎样利用它们与目标共同构成的局部结构？*

图卷积通过邻接归一化把邻居属性引入目标节点 @gcn。在标签不同的节点频繁相连的图上，邻居仍可能携带有用信息，但它们与目标自身的属性常有不同的预测含义。H2GCN 将自身表示与邻域表示分开处理 @h2。IGNN 进一步强调各跳特征独立变换的价值，使模型能够分别处理不同平滑程度的信号 @ignn。这些研究为选择传播尺度提供了依据。尺度选择之后，还需处理每个尺度内部的结构差异。

考虑两个三度节点，令它们具有相同的自身属性和相同的邻居属性多重集。若邻居的度也一致，两者的一步归一化聚合结果相同。给其中一对邻居连边，同时在外部调整连边以保持度数，就可能使其中一个中心节点参与三角形。增加传播步数有时能让差异显现，但这一办法依赖输入属性。图 1 给出一个更强的例子。

#pic("02_graphlets",[*图 1　多跳属性聚合的一个盲点。* 左图绿色边属于三角形，灰色边连接上下两个三角形。右侧二部图没有三角形。两图的节点数、度数和常量输入完全相同。第 5 节给出证明。])

图元轨道邻接为刻画这种差别提供了节点对层面的表示 @orbit。一个节点可以同时充当某条路径的端点和另一条路径的中心。即便两次出现涉及同一条原图边，沿这条边传递的消息也可根据两端扮演的角色分开计算。由此，模型可以在保留普通邻域聚合的同时，单独读取与目标形成某类结构的节点属性。

本文据此研究三个相互关联的问题。第一，如何让每一跳保留独立的属性变换，同时让节点对多个跳数的响应共同决定融合权重？第二，如何使结构分支接触与主干一致的输入，并保留有序角色对的方向？第三，若引入该分支以后分类效果改善，在什么条件下它能提供主干尚未保留的区分信息？下文给出具体构造、性质分析和初步实验。
#pagebreak()
= 相关工作
== 从网络深度到节点级传播尺度

Jumping Knowledge Networks 汇集不同深度的隐藏表示，使节点能够利用不同范围的上下文 @jk。MixHop 在同一层中并列计算多个邻接幂对应的传播结果，显式保留各阶信息 @mix。两类设计都能扩大可选的感受野，但深层表示还包含中间非线性变换，邻接幂则描述同一输入上的连续扩散。因此，即便最大传播步数相同，层间堆叠和层内多跳也可能给出不同的表示。

GAMLP 以注意力整合不同尺度的图信息 @gamlp。IGNN 从平滑与泛化之间的关系出发，强调对各跳表示分别建模 @ignn。本文沿用这一出发点，将跳数视为有序通道。每个通道先独立生成内容与响应分数，再通过一个跨跳交互矩阵共同决定各通道的权重。这样，一跳信息是否值得保留，可以同时取决于节点自身以及更长距离的响应。

== 从子图计数到有序节点对

子图计数为消息传递提供局部连通模式。Graph Substructure Networks 将子图同构计数编码为节点或边的结构描述，分析了由此获得的区分能力 @gsn。Lee 等提出的模体卷积网络进一步采用多跳模体邻接与注意力选择邻域 @mcn。由此可见，将高阶结构用作传播算子以及学习模体权重均已有先例。这里关注的细分问题是，同一图元中，接收者与发送者的角色如何共同确定参与聚合的节点及其相对贡献。

Windels 等定义了图元轨道邻接，研究随机游走与局部结构共现之间的联系，并通过轨道邻接嵌入分析不同关系的预测价值 @orbit。以三节点路径为例，接收端为路径中心时读入两个端点的消息，接收端为端点时则读入中心的消息。若只记录节点参与路径的总次数，这两种读取方式就难以复原。本文直接对轨道邻接执行行归一化，将其用于传播随分类训练更新的节点表示。

== 结构与属性的结合位置

StrucGCN 根据拓扑相似性构建结构矩阵，使局部没有连边的相似节点也能交换信息 @struc。HPGNN 将高阶拓扑结构纳入个性化 PageRank 近似，以刻画跨尺度相互作用 @hpg。前者扩展了结构相似节点的选择范围，后者改变了扩散过程。本文保留原图上的属性扩散，在第一层额外计算一组由小型诱导子图限定的条件邻域。

#note[本文的设计取舍][属性分支回答“读多远”，轨道分支回答“以什么角色读谁”。两条分支共享已经过同一次随机失活与特征变换的零跳表示。结构分支只修正一次首层输出，后续层可以继续传播这项修正。该限制使关系计算成本与主干层数解耦，也可能错过更深层的语义信息。]
#pagebreak()
= 问题定义与模型概览
== 图、属性与预测目标

给定无向简单图 $G=(V,E)$，记节点数为 $n$，二值邻接为 $A in {0,1}^(n times n)$，属性矩阵为 $X in RR^(n times f)$，类别数为 $c$。输入边先对称化、去重并移除自环。图元计数始终使用 $A$。属性扩散单独加入单位阵 $I$，得到
$ tilde(A) = A + I, quad tilde(D)_(i i) = sum_j tilde(A)_(i j), quad P = tilde(D)^(-1/2) tilde(A) tilde(D)^(-1/2). $

本文考虑传导式节点分类。训练时可见全图结构与节点属性，只有训练节点集 $V_"tr"$ 的标签参与梯度更新。令 $L$ 为主干模块数，$K$ 为每个模块中的传播步数，$d$ 为隐藏宽度，$p$ 为轨道分支投影宽度。所有节点向量按行存放。

== 两条计算路径的交点

#pic("01_architecture",[*图 2　Hidden27-QK 的首层数据流。* 蓝色路径保留零至 $K$ 跳属性，绿色路径按轨道聚合首层零跳表示。橙色连线指向两路共享的输入及门控计算。主干表示 $M$ 同时参与门控并沿直连路径进入加法节点。])

图 2 中有两次不同的选择。主干在 $K+1$ 个传播尺度之间分配权重，轨道分支在当前节点实际出现的角色关系之间分配权重。两组权重分别归一化。某节点即使拥有大量有效轨道，也不会因此在同一次归一化中挤占零跳属性的权重。

这两条路径还共享一次具体的特征变换。若输入随机失活遮住了某一属性，结构路径不能从原始属性矩阵中重新取回该值。另一方面，节点仍可从具有特定角色的其他节点读取信息。因此，两条路径之间的差别主要体现在聚合对象、归一化方式和可学习映射上。
#pagebreak()
= 多跳属性与轨道关系融合
== 各跳独立变换与联合评分

令 $H^((0))=X$。第 $ell$ 个模块接收上一模块输出，首先执行输入映射 $F_ell$。为简化记号，下文省略模块上标。$F_ell$ 可取恒等映射，或由随机失活、线性层和可选的批归一化及激活函数组成。定义
$ B_0 = F_ell (H^((ell-1))), quad B_k=P B_(k-1)+ bold(1) b_k, quad 1 <= k <= K. $ <diff>
$ U_k=phi_k (B_k), quad Z_k=op("ReLU")(U_k W_k), quad 0 <= k <= K. $ <proj>

其中 $b_k$ 是按行广播的可学习偏置。各跳的 $phi_k$ 独立执行随机失活和线性变换，按配置启用批归一化与激活。$U_k$ 与 $Z_k$ 的列数均为 $d$。@diff 中传给下一次扩散的是 $B_k$，因此 $phi_k$ 不改变后续跳的输入。若忽略偏置，则 $B_k=P^k B_0$。由于 $P$ 含自环并允许回走，第 $k$ 跳通道包含多种距离的贡献，并不只聚合最短路恰为 $k$ 的节点。

对节点 $i$，令 $z_(i k)$ 为 $Z_k$ 的第 $i$ 行。每一跳用独立的层归一化和向量 $a_k$ 形成标量分数，随后以矩阵 $T in RR^((K+1) times (K+1))$ 进行跨跳交互。
$ s_(i k)=op("LN")_k (z_(i k)) a_k, quad s_i=(s_(i 0),dots,s_(i K)). $
$ alpha_i = op("softmax") ((sigma(s_i) T)/(K+1)), quad M_i=(K+1) sum_(k=0)^K alpha_(i k) z_(i k). $ <hop>

这里 $sigma$ 为逐元素 Sigmoid。$T_(j k)$ 控制第 $j$ 跳的响应对第 $k$ 跳权重的影响。例如在 $K=1$ 时，一跳相对零跳的对数权重比可以写为
$ log (alpha_(i 1)/alpha_(i 0)) = 1/2 sum_(j=0)^1 sigma(s_(i j)) (T_(j 1)-T_(j 0)). $

即使两个节点具有相同的一跳分数，它们也可能因为零跳响应不同而得到不同的混合比例。@hop 外侧的系数使均匀权重对应各通道求和。改变 $K$ 因而还可能改变输出尺度，比较不同跳数时需要同时考虑这个因素。

== 轨道关系的定义

图元是小规模连通诱导子图。若图元的某个自同构能把一个顶点映射到另一个顶点，两者便属于同一顶点轨道。对每个包含 $i,j$ 的顶点集合 $S$，使用 $G[S]$ 中的角色编号 $o_S$ 和图内距离 $h_S$ 描述有序节点对。接收者写在前，发送者写在后。对 $i eq.not j$，关系 $r=(a,h,b)$ 的计数为
$ O_r [i,j] = sum_(S in cal(G)_(i j)) bold(1) {o_S(i)=a, h_S(i,j)=h, o_S(j)=b}. $ <count>

例如在三节点诱导路径 $i$—$j$—$k$ 中，两个端点均属轨道 1，中心属轨道 2。以 $i$ 为接收者时，$j$ 在一步关系 $(1,1,2)$ 中贡献一次，$k$ 在两步关系 $(1,2,1)$ 中贡献一次。以 $j$ 为接收者时，两个端点都对 $(2,1,1)$ 作出贡献。同一个顶点集合由此为不同接收者指定了不同的消息来源。
#pagebreak()
== 从诱导图元计数到传播算子

@count 中，$cal(G)_(i j)$ 包含所有同时覆盖 $i,j$ 且诱导出三节点或四节点连通图的顶点集合。每个集合计一次，令 $O_r[i,i]=0$。沿用轨道邻接的编号 @orbit，二至四节点的 9 种连通图元共有 15 种顶点轨道。按角色顺序和图元内距离展开可得 28 种关系。去掉单边对应的 $0$ 号到 $0$ 号关系后，剩余 27 种。去掉这一通道仍会保留在更大图元中直接相连的节点对。

#cap[表 1　有序角色对的完整划分。行内数字依次表示接收角色与发送角色]
#tab((1.6fr,5fr,0.7fr),
 [图元内距离],[有序角色对 $(a,b)$],[种数],
 [一步],[(1,2)　(2,1)　(3,3)　(4,5)　(5,4)　(5,5) \ (6,7)　(7,6)　(8,8)　(9,11)　(11,9)　(10,10) \ (10,11)　(11,10)　(12,13)　(13,12)　(13,13)　(14,14)],[18],
 [两步],[(1,1)　(4,5)　(5,4)　(6,6) \ (8,8)　(9,10)　(10,9)　(12,12)],[8],
 [三步],[(4,4)],[1])
#small[同一角色对可落在不同行中。例如四环内相邻顶点和相对顶点的角色均为 8。距离在诱导图元内部计算，原图中的外部捷径不改变该关系。]

计数可用局部邻域交集表示。令 $C=A^2$，$C_(i j)$ 为不同节点的共同邻居数。三角形中的边、开放路径的两个端点，以及开放路径端点接收中心消息的计数分别为
$ O_(3,1,3)[i,j] &= A_(i j) C_(i j), \
 O_(1,2,1)[i,j] &= (1-A_(i j)) C_(i j), \
 O_(1,1,2)[i,j] &= A_(i j) (d_j-1-C_(i j)). $ <tri>

其中 $d_j$ 为原图度数。最后一式从 $j$ 的邻居中扣除 $i$ 及会使路径闭合的共同邻居。交换两个角色得到转置矩阵。四节点计数还需排除额外连边。例如令 $C_(i j)^*$ 为共同邻居集合，$e(C_(i j)^*)$ 为该集合内部的边数。对于不相邻的 $i,j$，二者作为诱导四环对角点的次数为
$ O_(8,2,8)[i,j] = binom(C_(i j),2) - e(C_(i j)^*). $

共同邻居之间若存在边，四元组就多了一条弦，不能计入诱导四环。实现中用邻接平方、三次幂与三角形关联矩阵的乘积统计候选，再扣除回走与额外连边。以上计数仅依赖图结构，可在训练前完成。

#note[如何读表 1][轨道 4、5 是四节点路径的端点和内部点，6、7 是三叶星的叶与中心，8 属于四环。带尾三角形中，9 是悬挂端点，10 是两个普通三角形顶点，11 是连接尾边的顶点。缺一条边的四团中，12 和 13 分别是二度与三度顶点，14 属于完整四团。轨道 3 对应三角形。]
#pagebreak()
== 基于共享零跳表示的关系传播

令 $t_(i r)=sum_j O_r[i,j]$，有效关系集为 $cal(R)_i={r ∣ t_(i r)>0}$。按接收端对每种关系独立归一化，得到
$ R_r[i,j]=cases(O_r[i,j] / t_(i r) & quad t_(i r)>0, 0 & quad t_(i r)=0). $ <row>

首层的 $U_0$ 同时为属性通道和结构分支提供输入。分支以 $W_s in RR^(d times p)$ 将其投影到较窄的空间，记 $B=U_0 W_s$，第 $i$ 行为 $u_i$。沿各关系传播后，用关系专属的缩放和偏移进行逐维调制，形式借鉴 FiLM @film。
$ m_(i r) = sum_j R_r[i,j] u_j, quad v_(i r) = op("GELU")(gamma_r ⊙ m_(i r) + beta_r). $ <filmrel>

缩放 $gamma_r$ 和偏移 $beta_r$ 均为 $p$ 维可学习向量，初值分别为全一与全零。它们由关系编号索引。将非线性放在关系求和之前，使多种传播结果先各自变换。若提前把关系矩阵相加，后续计算一般无法还原这些独立响应。

== 有效关系上的加性注意力

节点的查询由自身投影生成，键由该关系聚合后的消息生成。令 $W_q,W_k in RR^(p times p)$，$rho_r$ 为关系向量，$pi_r$ 为标量先验，$w$ 为共享评分列向量。定义
$ e_(i r)=pi_r+tanh(u_i W_q+v_(i r) W_k+rho_r) w. $ <att>
$ omega_(i r) = exp(e_(i r)) / sum_(s in cal(R)_i) exp(e_(i s)), quad
 S_i = sum_(r in cal(R)_i) omega_(i r) v_(i r). $ <context>

@context 对非空集合中的有效关系求值，其余关系权重为零。若集合为空，直接定义 $S_i=0$。因此在孤立节点或只有单边的连通分量上，关系偏移不会产生虚假消息。这里 QK 表示查询和键各有投影，评分采用加性形式。查询能否改变关系间的相对排序，取决于非线性。若将@att 的双曲正切换成恒等映射，公共的查询项会在归一化时抵消。

== 首层残差与训练目标

用 $M_i$ 和 $S_i$ 的拼接预测逐维门值。输出映射 $W_o in RR^(p times d)$ 不含偏置。
$ g_i = sigma([M_i ∥ S_i] W_g + b_g), quad H_i^((1)) = M_i + g_i ⊙ (S_i W_o). $ <gate>

后续模块只输出@hop 的融合结果。将 $H^((L))$ 经随机失活和线性分类器得到类别分布 $hat(Y)=op("softmax")(op("Dropout")(H^((L))) W_c + b_c)$。以训练集上的交叉熵联合优化所有参数。
$ cal(L) = - 1 / abs(V_"tr") sum_(i in V_"tr") log hat(Y)_(i,y_i). $

两种注意力都只接受节点分类损失的监督。主干提供的 $M_i$ 影响门值，但不直接进入关系评分。即使两个节点的关系权重完全相同，它们也可以因主干表示不同而接收不同幅度的结构修正。

#pagebreak()
= 表示性质与计算代价
== 一个多跳聚合无法区分的例子

*命题 1。* 关闭随机失活，固定批归一化统计量。对图 1 的三棱柱图和完全二部图 $K_(3,3)$，若两图所有节点的初始向量相同，则任意有限的 $L,K$ 及任意一组共享主干参数均产生相同的节点表示。存在一组辅助分支参数，使两图的首层输出不同。

*证明。* 两图均为三正则图，故 $P=(A+I)/4$ 且 $P bold(1)=bold(1)$。将共同输入写成 $bold(1) x$。对任一行向量 $v$，有 $P (bold(1) v)=bold(1) v$。加入共享偏置后，每行仍相同。逐行变换、层归一化、跨跳评分与融合均保持这一性质。对跳数和模块数归纳，即得第一部分。

三棱柱图的每个节点都属于一个三角形，完全二部图中没有三角形。取 $W_s=0$，只让三角形关系的 $beta_r$ 在一个坐标上为 1，其余偏移均取零。令所有有效关系得分相等。三棱柱图在该坐标上的上下文为 $op("GELU")(1)/abs(cal(R)_i)>0$，另一图为零。令门值恒为 $1/2$，并令 $W_o$ 将该坐标映入一个输出维度，便得到不同的首层表示。$square$

该构造只利用关系是否存在，均匀融合也能实现。它给出了一种可区分情形，无法据此推断训练一定能找到这组参数，也无法推出学习权重优于均匀权重。要检验学习权重本身的贡献，可以在保持传播算子和门控不变时，将注意力替换为有效关系上的均值。

== 节点重排下的等变性

*命题 2。* 在确定性推理下，任给置换矩阵 $Q$，模型 $f$ 满足
$ f(Q A Q^⊤, Q X) = Q f(A,X). $

*证明。* 重编号在诱导顶点集合间给出双射，保留每个集合的同构类型、顶点角色和内部距离。因此 $O'_r=Q O_r Q^⊤$。归一化后的 $R_r$ 与 $P$ 也按相同方式变换。有效掩码只重排节点轴，关系编号保持不变。各跳变换、关系调制和门控均在节点间共享参数，归一化只跨跳或跨关系进行。逐层代入即可得到结论。$square$

== 初始化时的结构贡献

$W_o$ 从全零开始，因此给定相同的主干参数与随机掩码，初始预测与主干相同。记 $D_i=partial cal(L)/partial H_i^((1))$，则 $nabla_(W_o) cal(L)=sum_i S_i^⊤ (D_i ⊙ g_i)$。在初始步，结构路径中门控和上下文参数所接收的分类梯度为零，输出映射可以先更新。此后门值虽在零与一之间，$S_i W_o$ 的范数仍可增大，初始化本身不保证结构修正始终较小。

== 两种关系信息的边界

设某节点在一类关系下只有一个发送者。无论该发送者出现一次或多次，归一化后的消息都等于它的投影。更一般地，对任意正数 $lambda$，将某个非空行整体乘以 $lambda$ 不会改变 @row 的输出。该分支保留了关系是否存在以及关系内部各发送者的相对频次，丢失了行总量。因而仅凭输出不能判定某种图元在该节点周围出现了多少次。
#pagebreak()
== 时间、存储与实现边界

记 $m=op("nnz")(A+I)$，$R=27$，$M_O=sum_r op("nnz")(O_r)$，$C=K+1$。先假设传播宽度为 $d$。每层做 $K$ 次稀疏传播，对每个通道执行稠密变换，并为每个节点计算一次 $C times C$ 的跨跳交互。主干前向运算量为
$ cal(O)(L (K m d + n C d^2 + n C^2)). $

若首层直接传播宽度为 $f$ 的输入，应将该层传播项换成 $K m f$，并计入 $n C f d$ 的逐跳映射。若先做预投影，则额外计入 $n f d$。分类器另需 $cal(O)(n d c)$。在稀疏存储下，首层辅助分支的前向开销为
$ cal(O)(M_O p + n R p^2 + n d p + n d (d+p)). $

依次对应轨道传播、关系键变换、输入输出投影及门控。查询只计算一次。逐关系调制与掩码归一化另有 $cal(O)(n R p)$ 的低阶项。分支可训练参数数目为
$ d^2 + 3 d p + d + 2 p^2 + (3 R+1)p + R. $

这一表达式包含门控偏置、关系先验、角色向量和共享评分向量。例如 $d=128,p=64$ 时分支有 54 555 个参数。门控矩阵本身就含有 $d(d+p)$ 个权重，因此共享投影只能减少一部分代价。

#cap[算法 1　一次全图前向计算]
#tab((1.0fr,5fr),
 [阶段],[计算内容],
 [预处理],[构造 $P$。逐关系计算 $O_r$，记录有效行并归一化，将非空行按关系顺序堆叠成矩阵 $R_*$。],
 [逐层更新],[置 $H=X$。依次遍历 $ell=1,dots,L$，从当前 $H$ 递推得到各跳输入并独立变换，计算 $M$，保留 $U_0$。],
 [仅首层],[计算 $R_* (U_0 W_s)$，按有效行索引还原关系与节点坐标。计算 $S$ 和门值，将残差加至 $M$ 并赋给 $H$。],
 [后续层],[直接令 $H=M$。所有模块完成后，由线性分类器给出各节点的类别分数。])

即使只乘非空行，恢复后的消息张量仍需要 $cal(O)(n R p)$ 空间。若非空行总数为 $a$，采用稠密乘法时算子存储和乘法代价分别变为 $cal(O)(a n)$ 与 $cal(O)(a n p)$。实现按压缩矩阵的单精度存储量是否超过 512 MiB 选择稠密或稀疏计算。

以上代价不含一次性图元构建。稀疏图的 $A^2$ 或 $A^3$ 仍可能接近稠密，三角形关联矩阵也可能占用大量内存。若只报告训练轮耗时，就会低估构建高阶关系的实际成本。

#note[传播范围][忽略训练期批统计量的跨节点耦合，在推理时，属性路径直接读取的最远输入节点至多相距 $L K$ 条边。轨道路径在首层最多跨越三条边，后续还可传播 $(L-1)K$ 步。两者合并后的距离上界为 $max(L K,3+(L-1)K)$。该上界描述可能影响预测的节点范围，无法度量各距离的实际贡献。]

#pagebreak()
= 初步实验
== 数据集与设置

选取 Roman-Empire、Chameleon 和 Squirrel 进行节点分类。后两者使用过滤重复节点的版本，以减小重复样本对评估的影响 @crit。每个数据集采用十个固定划分，训练、验证与测试节点约占 48%、32% 和 20%。使用 Adam 优化，最多训练 2 000 轮，按验证准确率选择每个划分的检查点。对照主干保留多跳变换和节点级通道融合，移除完整的轨道分支。

== 分类结果

#cap[表 2　同批主干与 Hidden27-QK 的测试结果，单位为 %]
#tab((1.42fr,0.82fr,1.38fr,1.38fr,1fr),
 [数据集],[$L times K$],[主干准确率],[本文准确率],[本文宏 F1],
 [Roman-Empire],[$5 times 1$],[88.01 ± 0.65],[89.61 ± 0.60],[86.98],
 [Chameleon],[$5 times 1$],[47.08 ± 5.21],[48.54 ± 5.14],[42.22],
 [Squirrel],[$3 times 1$],[42.76 ± 1.67],[44.16 ± 1.68],[36.68])
#small[准确率为十个划分的均值 ± 样本标准差，宏平均 F1 为十个划分的均值。各图分别按平均测试准确率选择 QK 配置，表中结果用于探索性比较。]

三个数据集上的平均准确率均高于同批主干。表 2 中每个模块均使用零跳与一跳通道，因此这组结果主要反映在多层主干中加入轨道分支后的整体表现。更长的层内传播以及学习式关系加权各自能带来多少收益，仍需单独对照。

= 局限与讨论

轨道分支只利用三至四节点的连通诱导子图。行归一化保留关系内各发送者的相对频率，却无法直接反映同一结构出现的总次数。在有向图上，节点担任的图元角色也无法完全恢复无向化之前的边方向。对于大规模网络，图元计数产生的中间矩阵可能成为主要的存储开销。

另一个限制来自结构信息和属性信息的共同变化。某类关系出现时，模型既能观察到这类关系的存在，也能读取相应节点的属性。后续可保留有效关系掩码，将每种关系的消息换成可学习的常量，再恢复真实发送者的属性。两种设置的差异有助于判断角色条件下的属性传播贡献了多少信息。

= 结论

本文从同一传播距离内的角色差异出发，将多跳属性融合与有序图元轨道传播结合起来。主干分别变换各跳属性，结构分支复用首层零跳表示，按关系读取邻域并以门控残差修正首层输出。正则图上的构造表明，在多跳扩散结果完全相同的条件下，轨道关系的存在性仍可提供区分信息。初步实验支持继续考察这一结构补充方式，其跨图泛化能力还需在独立选参协议下检验。
#pagebreak()
#set text(lang:"en",size:10.8pt)
#set par(leading:0.54em,spacing:0.62em,first-line-indent:0pt,justify:false)
#bibliography("references.bib",title:"参考文献",style:"ieee")
