// Coordinates in film pixels, origin at top left. A Pose scopes all transforms.
#pragma once
#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>
using std::string;
using std::to_string;
using P = CGPoint;
using C = unsigned;
constexpr double pi = M_PI, tau = 2*M_PI;
constexpr C ink=0x140f3b, night=0x171044, milk=0xfffbe7, mist=0xc9d9ff,
    sun=0xffdc52, tangerine=0xff8425, mint=0x44fadc, rose=0xff668c, ice=0x79dfff;
constexpr C colors[]={mint,sun,rose,milk};
const string names[]={"Unsteered", "Filtered", "Random", "M0"};
CGContextRef ctx;
CGColorSpaceRef rgb;
double clockTime;
double clamp(double u){return std::clamp(u,0.,1.);}
double mix(double a,double b,double u){return a+(b-a)*u;}
double smooth(double u){u=clamp(u); return u*u*(3-2*u);}
double ease(double t,double in,double out){return smooth((t-in)/(out-in));}
double window(double t,double a,double b,double d=.38){return ease(t,a,a+d)*(1-ease(t,b-d,b));}
double pop(double t,double start,double duration=.65){
    double z=clamp((t-start)/duration)-1;
    return 1+2.6*z*z*z+1.6*z*z;
}
P lerp(P a,P b,double u){return {mix(a.x,b.x,u),mix(a.y,b.y,u)};}
P cubic(P a,P b,P c,P d,double u){
    P m=lerp(b,c,u);
    return lerp(lerp(lerp(a,b,u),m,u),lerp(m,lerp(c,d,u),u),u);
}
double rnd(int n){double k=sin(n*83.29+2.91)*41782.297;return k-floor(k);}
double ch(C c,int n){return ((c>>n)&255)/255.;}
void fill(C c,double opacity=1){CGContextSetRGBFillColor(ctx,ch(c,16),ch(c,8),ch(c,0),opacity);}
void pen(C c,double w,double opacity=1){
    CGContextSetRGBStrokeColor(ctx,ch(c,16),ch(c,8),ch(c,0),opacity);
    CGContextSetLineWidth(ctx,w);
}
struct Pose{
    Pose(double x=0,double y=0,double scale=1,double turn=0){
        CGContextSaveGState(ctx); CGContextTranslateCTM(ctx,x,y);
        if(turn) CGContextRotateCTM(ctx,turn);
        scale=std::max(.0001,scale); CGContextScaleCTM(ctx,scale,scale);
    }
    ~Pose(){CGContextRestoreGState(ctx);}
};
void fade(double a){CGContextSetAlpha(ctx,clamp(a));}
void rect(double x,double y,double w,double h,C c,double a=1,double r=0){
    if(w<=0 || h<=0) return;
    fill(c,a); auto b=CGRectMake(x,y,w,h);
    if(r<=0){CGContextFillRect(ctx,b);return;}
    r=std::min({w/2,h/2,r}); auto p=CGPathCreateWithRoundedRect(b,r,r,nullptr);
    CGContextAddPath(ctx,p); CGContextFillPath(ctx); CGPathRelease(p);
}
void oval(double x,double y,double rx,double ry,C c,double a=1){
    fill(c,a);CGContextFillEllipseInRect(ctx,CGRectMake(x-rx,y-ry,2*rx,2*ry));
}
void dot(double x,double y,double r,C c,double a=1){oval(x,y,r,r,c,a);}
void rim(double x,double y,double rx,double ry,C c,double w,double a=1){
    pen(c,w,a);CGContextStrokeEllipseInRect(ctx,CGRectMake(x-rx,y-ry,2*rx,2*ry));
}
void arc(double x,double y,double r,double from,double to,C c,double w,double a=1){
    if(to<=from)return;
    pen(c,w,a);CGContextBeginPath(ctx);CGContextAddArc(ctx,x,y,r,from,to,0);CGContextStrokePath(ctx);
}
void poly(std::initializer_list<P> pts,C c,double a=1){
    fill(c,a);CGContextBeginPath(ctx);CGContextAddLines(ctx,pts.begin(),pts.size());CGContextFillPath(ctx);
}
void line(P a,P b,C c,double w,double alpha=1){
    pen(c,w,alpha);CGContextBeginPath(ctx);CGContextMoveToPoint(ctx,a.x,a.y);
    CGContextAddLineToPoint(ctx,b.x,b.y);CGContextStrokePath(ctx);
}
void curve(P a,P b,P c,P d,C col,double w,double alpha=1){
    pen(col,w,alpha);CGContextBeginPath(ctx);CGContextMoveToPoint(ctx,a.x,a.y);
    CGContextAddCurveToPoint(ctx,b.x,b.y,c.x,c.y,d.x,d.y);CGContextStrokePath(ctx);
}
// Arbitrary time-parametrized paths are shared by contrails, particles and actors.
template<class F> void trace(F point,double start,double end,C c,double width,double a=1,int n=100){
    if(end<=start)return;
    pen(c,width,a);CGContextBeginPath(ctx); P p=point(start);CGContextMoveToPoint(ctx,p.x,p.y);
    for(int i=1;i<=n;i++){p=point(mix(start,end,double(i)/n));CGContextAddLineToPoint(ctx,p.x,p.y);}
    CGContextStrokePath(ctx);
}
void wash(C c,C d,double top=0,double bottom=1080,double a=1,double b=1){
    double stops[]={ch(c,16),ch(c,8),ch(c,0),a,ch(d,16),ch(d,8),ch(d,0),b};
    auto g=CGGradientCreateWithColorComponents(rgb,stops,nullptr,2);
    CGContextDrawLinearGradient(ctx,g,{0,top},{0,bottom},0);CGGradientRelease(g);
}
void glint(double x,double y,double r,C c){
    Pose p(x,y,r);poly({{0,-1},{.2,-.21},{.78,0},{.2,.21},{0,1},{-.2,.21},{-.78,0},{-.2,-.21}},c);
}
enum Face{Heavy,Bold,Book};
// Core Text advances, including kerning, are used for both fitting and centering.
void txt(string s,double x,double y,double size,C col=milk,double width=1700,Face style=Heavy,double align=.5){
    static std::map<std::tuple<string,double,Face>,CTLineRef> lines;
    auto &l=lines[{s,size,style}];
    if(!l){
        auto face=style==Heavy?CFSTR("AvenirNext-Heavy"):style==Bold?CFSTR("AvenirNext-Bold"):CFSTR("AvenirNext-DemiBold");
        auto font=CTFontCreateWithName(face,size,nullptr);
        auto str=CFStringCreateWithCString(nullptr,s.c_str(),kCFStringEncodingUTF8);
        const void *keys[]={kCTFontAttributeName,kCTForegroundColorFromContextAttributeName};
        const void *values[]={font,kCFBooleanTrue};
        auto att=CFDictionaryCreate(nullptr,keys,values,2,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
        auto attr=CFAttributedStringCreate(nullptr,str,att);
        l=CTLineCreateWithAttributedString(attr);
        CFRelease(attr);CFRelease(att);CFRelease(str);CFRelease(font);
    }
    double w=CTLineGetTypographicBounds(l,nullptr,nullptr,nullptr),k=std::min(1.,width/w);
    if(size*k<31){fprintf(stderr,"Type too small (%.1f px): %s\n",size*k,s.c_str());exit(2);}
    Pose p(x-align*k*w,y+.34*size*k,k); CGContextScaleCTM(ctx,1,-1);
    CGContextSetTextMatrix(ctx,CGAffineTransformIdentity);CGContextSetTextPosition(ctx,0,0);
    fill(col);CTLineDraw(l,ctx);
}
void left(string s,double x,double y,double size,C col=milk,double width=1700,Face style=Heavy){txt(s,x,y,size,col,width,style,0);}
void rise(string s,double x,double y,double size,C col,double width,double u,Face style=Heavy){
    if(u<=0)return;
    Pose p(0,36*(1-u));fade(u);txt(s,x,y,size,col,width,style);
}
void mark(int arm,double x,double y,double r){
    C c=colors[arm];dot(x,y,r+5,ink);
    if(arm==0)dot(x,y,r,c);
    if(arm==1)poly({{x,y-r*1.2},{x+r*1.2,y},{x,y+r*1.2},{x-r*1.2,y}},c);
    if(arm==2)poly({{x,y-r*1.26},{x+r*1.15,y+.85*r},{x-r*1.15,y+.85*r}},c);
    if(arm==3)glint(x,y,r*1.55,c);
}
