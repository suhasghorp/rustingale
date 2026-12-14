#include <ql/quantlib.hpp>
#include <ql/experimental/credit/all.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib; using namespace std;
typedef vector<vector<Real>> W;
struct Setup { Date today; ext::shared_ptr<Pool> pool; vector<string> names; vector<Handle<DefaultProbabilityTermStructure>> ts; vector<Real> notionals;
 Setup(vector<Real> h, vector<Real> n, Date t=Date(19,March,2014)):today(t),notionals(n){ Settings::instance().evaluationDate()=today; pool=ext::make_shared<Pool>();
  auto key=NorthAmericaCorpDefaultKey(EURCurrency(),SeniorSec,Period(),1.);
  for(Size i=0;i<h.size();i++){ names.push_back(string("Acme")+to_string(i)); ts.emplace_back(ext::make_shared<FlatHazardRate>(today,h[i],Actual365Fixed())); ts.back()->enableExtrapolation();
   vector<Issuer::key_curve_pair> c(1,make_pair(key,ts[i])); pool->add(names[i],Issuer(c),key);} }
 ext::shared_ptr<Basket> basket(Real a,Real d){return ext::make_shared<Basket>(today,names,notionals,pool,a,d);} };
template<class F> string safe(F f){ ostringstream o; o<<setprecision(12); try{o<<f();}catch(exception&e){o<<"ERR("<<string(e.what()).substr(0,60)<<")";} return o.str(); }
