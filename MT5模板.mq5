//+------------------------------------------------------------------+
//| LGB_Array_EA.mq5                                                 |
//+------------------------------------------------------------------+
#property strict
#property version   "1.01"
#property description "LightGBM 数组推理 EA（不依赖 ONNX）"

#include <lgb_model1.mqh>

input double InpLot       = 0.10;
input int    InpMagic     = 20251103;
input double InpBuyProb   = 0.60;
input double InpSellProb  = 0.40;
input int    InpHoldBars  = 1;      // 持仓K线数：1=下一根收线平仓，2=持有两根后收线平仓…

datetime gLastBar  = 0;
datetime gEntryBar = 0;   // 开仓时所在K线的时间
const int N = 5;
int gDbgCount = 0;

//+------------------------------------------------------------------+
double WalkTree(int root, const double &feat[])
{
   int node = root;
   while(LGB_Feature[node] != -2)
   {
      int f = LGB_Feature[node];
      double thr = (double)LGB_Threshold[node] / 1000000.0;
      if(feat[f] <= thr)
         node = LGB_LeftChild[node];
      else
         node = LGB_RightChild[node];
   }
   return LGB_LeafValue[node];
}

//+------------------------------------------------------------------+
double PredictProbability(const double &feat[])
{
   double raw = 0.0;
   for(int t = 0; t < LGB_TREE_COUNT; t++)
      raw += WalkTree(LGB_TreeRoot[t], feat);
   return 1.0 / (1.0 + MathExp(-raw));
}

//+------------------------------------------------------------------+
int OnInit()
{
   Print("数组模型 EA 初始化，节点数=", LGB_NODE_COUNT, " 树数=", LGB_TREE_COUNT,
         " 持仓K线数=", InpHoldBars);
   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
void OnTick()
{
   datetime cur = iTime(_Symbol, PERIOD_M5, 0);
   if(cur == gLastBar) return;   // 每根K线只处理一次（收线后第一次tick）
   gLastBar = cur;

   //----- 1. 先处理平仓（到点则平仓）-----
   if(CheckClose())
      return;   // 本根已平仓，本轮不再开新仓

   //----- 2. 计算特征并推理 -----
   MqlRates r[];
   if(CopyRates(_Symbol, PERIOD_M5, 0, 6, r) < 6) return;

   double feat[5];
   for(int i = 0; i < N; i++)
   {
      double c = r[5 - i].close;
      double p = r[4 - i].close;
      if(p == 0.0) return;
      feat[i] = (c - p) / p;
   }

   double prob = PredictProbability(feat);

   if(gDbgCount < 30)
   {
      Print("prob=", DoubleToString(prob, 4),
            " feat=", DoubleToString(feat[0], 6), ",",
            DoubleToString(feat[1], 6), ",",
            DoubleToString(feat[2], 6), ",",
            DoubleToString(feat[3], 6), ",",
            DoubleToString(feat[4], 6));
      gDbgCount++;
   }

   //----- 3. 开仓 -----
   if(prob > InpBuyProb)  Trade(ORDER_TYPE_BUY);
   if(prob < InpSellProb) Trade(ORDER_TYPE_SELL);
}

//+------------------------------------------------------------------+
// 判断是否到达平仓K线，是则平掉本EA的持仓
bool CheckClose()
{
   if(InpHoldBars <= 0) return false;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong t = PositionGetTicket(i);
      if(t == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;

      // 用开仓时间与当前K线时间比较已过的K线根数
      datetime openTime = (datetime)PositionGetInteger(POSITION_TIME);
      int barsHeld = BarsHeldByTime(openTime);

      if(barsHeld >= InpHoldBars)
         ClosePosition(t);
   }
   return false;
}

//+------------------------------------------------------------------+
// 计算开仓时间之后已经收线的K线根数
int BarsHeldByTime(datetime openTime)
{
   // 当前未收线K线的开盘时间
   datetime curOpen = iTime(_Symbol, PERIOD_M5, 0);
   int periodSec = PeriodSeconds(PERIOD_M5);

   // 开仓时所在K线的开盘时间
   datetime openBar = (datetime)(((long)openTime / periodSec) * periodSec);

   // 已收线K线根数 = (当前K线开盘 - 开仓K线开盘) / 周期
   if(curOpen <= openBar) return 0;
   return (int)((curOpen - openBar) / periodSec);
}

//+------------------------------------------------------------------+
void ClosePosition(ulong ticket)
{
   MqlTradeRequest req = {};
   MqlTradeResult  res = {};

   if(!PositionSelectByTicket(ticket)) return;

   ENUM_POSITION_TYPE ptype = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);

   req.action    = TRADE_ACTION_DEAL;
   req.symbol    = _Symbol;
   req.volume    = PositionGetDouble(POSITION_VOLUME);
   req.position  = ticket;
   req.magic     = InpMagic;
   req.deviation = 20;
   req.type_filling = ORDER_FILLING_IOC;

   if(ptype == POSITION_TYPE_BUY)
   {
      req.type  = ORDER_TYPE_SELL;
      req.price = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   }
   else
   {
      req.type  = ORDER_TYPE_BUY;
      req.price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   }

   if(!OrderSend(req, res))
      Print("平仓失败 ticket=", ticket, " retcode=", res.retcode, " ", res.comment);
}

//+------------------------------------------------------------------+
void Trade(ENUM_ORDER_TYPE type)
{
   // 已有持仓则不再开新仓
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong t = PositionGetTicket(i);
      if(t == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagic) return;
   }

   MqlTradeRequest req = {};
   MqlTradeResult  res = {};
   req.action    = TRADE_ACTION_DEAL;
   req.symbol    = _Symbol;
   req.volume    = InpLot;
   req.type      = type;
   req.price     = (type == ORDER_TYPE_BUY) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK)
                                            : SymbolInfoDouble(_Symbol, SYMBOL_BID);
   req.magic     = InpMagic;
   req.deviation = 20;
   req.type_filling = ORDER_FILLING_IOC;

   if(OrderSend(req, res))
      Print("开仓 ", EnumToString(type), " 价格=", req.price, " retcode=", res.retcode);
   else
      Print("开仓失败 retcode=", res.retcode, " ", res.comment);
}